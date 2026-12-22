"""AI Task support for Custom Conversation."""

import base64
import re
from typing import Any

from litellm import RateLimitError
from litellm.types.completion import ChatCompletionMessageParam
from litellm.types.llms.openai import ChatCompletionToolParam
from openai import OpenAIError
from probatio import to_openapi
import voluptuous as vol

from homeassistant.components import ai_task, conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import slugify
from homeassistant.util.json import json_loads_object

from . import CustomConversationConfigEntry
from .const import (
    CONF_MAX_TOKENS,
    DEFAULT_AI_TASK_MAX_TOKENS,
    DOMAIN,
    LOGGER,
    SUBENTRY_TYPE_AI_TASK,
)
from .conversation import (
    MAX_TOOL_ITERATIONS,
    CustomConversationEntity,
    _convert_content_to_param,
    _format_tool,
)

# The API only accepts schema names up to this length
MAX_SCHEMA_NAME_LENGTH = 64

CODE_FENCE = re.compile(r"\s*```(?:json)?\s*(.*?)\s*```\s*", re.DOTALL | re.IGNORECASE)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: CustomConversationConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up AI Task entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_AI_TASK:
            continue

        async_add_entities(
            [CustomConversationAITaskEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


def _adjust_schema(schema: dict[str, Any]) -> None:
    """Adjust a schema to the rules of strict structured output.

    Strict mode wants every property to be required and no additional ones, so
    optional properties are made nullable instead.
    """
    if schema.get("type") == "array" and "items" in schema:
        _adjust_schema(schema["items"])

    if schema.get("type") != "object" or "properties" not in schema:
        return

    schema.setdefault("additionalProperties", False)
    required = schema.setdefault("required", [])
    for name, prop in schema["properties"].items():
        _adjust_schema(prop)
        if name in required:
            continue
        required.append(name)
        if "type" in prop:
            prop["type"] = [prop["type"], "null"]
        if "enum" in prop:
            prop["enum"] = [*prop["enum"], None]


def _format_response_format(name: str, structure: vol.Schema) -> dict[str, Any]:
    """Convert the structure of a task to a Chat Completions response format."""
    schema = to_openapi(structure, custom_serializer=llm.selector_serializer)
    _adjust_schema(schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": slugify(name)[:MAX_SCHEMA_NAME_LENGTH] or "response",
            "strict": True,
            "schema": schema,
        },
    }


def _parse_structured_reply(text: str) -> dict[str, Any]:
    """Parse the JSON object in a reply."""
    if match := CODE_FENCE.fullmatch(text):
        text = match[1]
    try:
        return json_loads_object(text)
    except ValueError as err:
        LOGGER.error("Failed to parse structured reply: %s. Reply: %s", err, text)
        raise HomeAssistantError(
            "The model did not reply with a valid JSON object. If the reply was cut"
            " off, increase Max Tokens for this AI task"
        ) from err


def _format_attachments(
    attachments: list[conversation.Attachment],
) -> list[dict[str, Any]]:
    """Read attachments and convert them to Chat Completions content parts."""
    parts: list[dict[str, Any]] = []
    for attachment in attachments:
        mime_type = attachment.mime_type
        if not mime_type.startswith(("image/", "application/pdf")):
            raise HomeAssistantError(
                "Only images and PDF files are supported as attachments,"
                f" `{attachment.media_content_id}` is {mime_type}"
            )
        try:
            content = base64.b64encode(attachment.path.read_bytes()).decode()
        except OSError as err:
            raise HomeAssistantError(
                f"Could not read attachment `{attachment.media_content_id}`: {err}"
            ) from err
        data_url = f"data:{mime_type};base64,{content}"
        if mime_type.startswith("image/"):
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
        else:
            parts.append(
                {
                    "type": "file",
                    "file": {"filename": attachment.path.name, "file_data": data_url},
                }
            )
    return parts


class CustomConversationAITaskEntity(ai_task.AITaskEntity):
    """Custom Conversation AI Task entity."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_features = (
        ai_task.AITaskEntityFeature.GENERATE_DATA
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
    )

    # Send requests exactly like the conversation agent does
    _async_generate_completion = CustomConversationEntity._async_generate_completion

    def __init__(
        self, entry: CustomConversationConfigEntry, subentry: ConfigSubentry
    ) -> None:
        """Initialize the entity."""
        self.entry = entry
        self.subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="Custom",
            model=subentry.data[CONF_MODEL],
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle a generate data task."""
        response_format = None
        if task.structure:
            response_format = _format_response_format(task.name, task.structure)

        await self._async_handle_chat_log(chat_log, response_format)

        reply = chat_log.content[-1]
        if not isinstance(reply, conversation.AssistantContent):
            # Nothing is added to the chat log for an empty reply
            raise HomeAssistantError("The model returned an empty reply")
        text = reply.content or ""

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=_parse_structured_reply(text) if task.structure else text,
        )

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        response_format: dict[str, Any] | None,
    ) -> None:
        """Generate a reply to the chat log, running tools if the task has any."""
        tools: list[ChatCompletionToolParam] | None = None
        if chat_log.llm_api:
            tools = [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
        messages: list[ChatCompletionMessageParam] = [
            _convert_content_to_param(content) for content in chat_log.content
        ]

        # Attachments belong to the instructions, which are the last message
        instructions = chat_log.content[-1]
        if (
            isinstance(instructions, conversation.UserContent)
            and instructions.attachments
        ):
            messages[-1]["content"] = [
                {"type": "text", "text": instructions.content},
                *await self.hass.async_add_executor_job(
                    _format_attachments, instructions.attachments
                ),
            ]

        for _iteration in range(MAX_TOOL_ITERATIONS):
            try:
                stream = await self._async_generate_completion(
                    entry=self.entry,
                    messages=messages,
                    tools=tools,
                    conversation_id=chat_log.conversation_id,
                    model=self.subentry.data[CONF_MODEL],
                    max_tokens=self.subentry.data.get(
                        CONF_MAX_TOKENS, DEFAULT_AI_TASK_MAX_TOKENS
                    ),
                    response_format=response_format,
                )
                messages.extend(
                    [
                        _convert_content_to_param(content)
                        async for content in chat_log.async_add_delta_content_stream(
                            self.entity_id, stream
                        )
                    ]
                )
            except RateLimitError as err:
                raise HomeAssistantError("Rate limited or insufficient funds") from err
            except OpenAIError as err:
                raise HomeAssistantError(f"Error talking to the LLM: {err}") from err

            if not chat_log.unresponded_tool_results:
                break
