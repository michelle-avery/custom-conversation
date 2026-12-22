"""Tests for the AI Task platform."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from litellm.exceptions import APIConnectionError
import pytest
import requests

from custom_components.custom_conversation.ai_task import _adjust_schema
from custom_components.custom_conversation.const import (
    CONF_MAX_TOKENS,
    DEFAULT_AI_TASK_MAX_TOKENS,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
)
from homeassistant.components import ai_task, media_source
from homeassistant.config_entries import SOURCE_USER, ConfigSubentryData
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component

from pytest_homeassistant_custom_component.common import MockConfigEntry

ENTITY_ID = "ai_task.test_task"
STRUCTURE = {
    "legs": {"description": "Number of legs", "selector": {"number": {}}},
    "animal": {
        "required": True,
        "selector": {"select": {"options": ["chicken", "dog"]}},
    },
}


@pytest.fixture
async def ai_task_entry(
    hass: HomeAssistant, config_entry: MockConfigEntry
) -> MockConfigEntry:
    """Set up an entry like the default one, but with an AI task."""
    entry = MockConfigEntry(
        title="With task",
        version=config_entry.version,
        domain=DOMAIN,
        data=dict(config_entry.data),
        options=dict(config_entry.options),
        subentries_data=[
            ConfigSubentryData(
                data={CONF_MODEL: "task-model", CONF_MAX_TOKENS: 1234},
                subentry_type=SUBENTRY_TYPE_AI_TASK,
                title="Test task",
                unique_id=None,
            )
        ],
    )
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    return entry


@pytest.fixture
def mock_completion():
    """Mock the LiteLLM router; set reply to choose what the LLM streams."""

    async def _stream(text: str):
        def chunk(finish_reason=None, **delta):
            delta = {"role": None, "content": None, "tool_calls": None, **delta}
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=finish_reason, delta=SimpleNamespace(**delta)
                    )
                ]
            )

        yield chunk(role="assistant", content="")
        # Split the reply, as a real stream would
        yield chunk(content=text[:5])
        yield chunk(content=text[5:])
        yield chunk(finish_reason="stop")

    with patch(
        "custom_components.custom_conversation.conversation.Router"
    ) as mock_router:
        completion = AsyncMock(side_effect=lambda **_: _stream(completion.reply))
        completion.router = mock_router
        mock_router.return_value.acompletion = completion
        yield completion


async def _generate(hass: HomeAssistant, **data) -> dict:
    """Call the generate data action."""
    return await hass.services.async_call(
        ai_task.DOMAIN,
        "generate_data",
        {
            "task_name": "Test Task!",
            "entity_id": ENTITY_ID,
            "instructions": "Count the legs",
            **data,
        },
        blocking=True,
        return_response=True,
    )


async def test_entities(hass: HomeAssistant, ai_task_entry: MockConfigEntry):
    """Test that only the entry with an AI task gets an AI task entity."""
    assert hass.states.async_entity_ids("ai_task") == [ENTITY_ID]
    assert set(hass.states.async_entity_ids("conversation")) >= {
        "conversation.test",
        "conversation.with_task",
    }
    assert (
        hass.states.get(ENTITY_ID).attributes["supported_features"]
        == ai_task.AITaskEntityFeature.GENERATE_DATA
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
    )
    subentry_id = next(iter(ai_task_entry.subentries))
    assert er.async_get(hass).async_get(ENTITY_ID).config_subentry_id == subentry_id


async def test_generate_text(
    hass: HomeAssistant, ai_task_entry: MockConfigEntry, mock_completion: AsyncMock
):
    """Test that a task without a structure returns the reply text."""
    mock_completion.reply = "Six legs"

    result = await _generate(hass)

    assert result["data"] == "Six legs"
    kwargs = mock_completion.call_args.kwargs
    assert result["conversation_id"] == kwargs["user"]
    assert "response_format" not in kwargs
    assert kwargs["model"] == "openai/task-model"
    assert kwargs["max_tokens"] == 1234
    assert kwargs["messages"][0]["role"] == "system"
    assert kwargs["messages"][1] == {"role": "user", "content": "Count the legs"}
    # The connection settings are the ones of the integration
    params = mock_completion.router.call_args.kwargs["model_list"][0]["litellm_params"]
    assert params["api_base"] == "https://api.openai.com/v1"
    assert params["api_key"] == "test-api-key"


async def test_generate_structured(
    hass: HomeAssistant, ai_task_entry: MockConfigEntry, mock_completion: AsyncMock
):
    """Test that a structure is sent as a JSON schema and the reply is parsed."""
    mock_completion.reply = '{"legs": 6, "animal": "dog"}'

    result = await _generate(hass, structure=STRUCTURE)

    assert result["data"] == {"legs": 6, "animal": "dog"}
    assert mock_completion.call_args.kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "test_task",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    # Strict mode has no optional properties, only nullable ones
                    "legs": {
                        "type": ["number", "null"],
                        "description": "Number of legs",
                    },
                    "animal": {"type": "string", "enum": ["chicken", "dog"]},
                },
                "required": ["animal", "legs"],
                "additionalProperties": False,
            },
        },
    }


@pytest.mark.parametrize(
    "reply",
    ['```json\n{"legs": 6}\n```', '```\n{"legs": 6}\n```\n', ' ```JSON {"legs": 6}```'],
)
async def test_generate_structured_code_fence(
    hass: HomeAssistant,
    ai_task_entry: MockConfigEntry,
    mock_completion: AsyncMock,
    reply: str,
):
    """Test that a code fence around the JSON is ignored."""
    mock_completion.reply = reply
    assert (await _generate(hass, structure=STRUCTURE))["data"] == {"legs": 6}


@pytest.mark.parametrize("reply", ["Six legs", '{"legs": 6', "6"])
async def test_generate_structured_invalid_json(
    hass: HomeAssistant,
    ai_task_entry: MockConfigEntry,
    mock_completion: AsyncMock,
    reply: str,
):
    """Test that a reply that isn't a JSON object raises a clear error."""
    mock_completion.reply = reply
    with pytest.raises(HomeAssistantError, match="valid JSON object"):
        await _generate(hass, structure=STRUCTURE)


async def test_generate_api_error(
    hass: HomeAssistant, ai_task_entry: MockConfigEntry, mock_completion: AsyncMock
):
    """Test that API errors are raised as Home Assistant errors."""
    error = APIConnectionError(
        message="no route", llm_provider="openai", model="task-model"
    )

    async def _failing_stream():
        raise error
        yield

    for side_effect in (error, lambda **_: _failing_stream()):
        mock_completion.side_effect = side_effect
        with pytest.raises(HomeAssistantError):
            await _generate(hass)


async def test_generate_empty_reply(
    hass: HomeAssistant, ai_task_entry: MockConfigEntry, mock_completion: AsyncMock
):
    """Test that an empty reply raises a clear error."""
    mock_completion.reply = ""
    with pytest.raises(HomeAssistantError, match="empty reply"):
        await _generate(hass)


async def _generate_with_files(hass: HomeAssistant, files: dict[Path, str]) -> dict:
    """Call the generate data action with files as attachments."""
    with patch(
        "homeassistant.components.media_source.async_resolve_media",
        side_effect=[
            media_source.PlayMedia(url="", mime_type=mime_type, path=path)
            for path, mime_type in files.items()
        ],
    ):
        return await _generate(
            hass,
            attachments=[
                {
                    "media_content_id": f"media-source://media/{path.name}",
                    "media_content_type": mime_type,
                }
                for path, mime_type in files.items()
            ],
        )


async def test_generate_with_attachments(
    hass: HomeAssistant,
    ai_task_entry: MockConfigEntry,
    mock_completion: AsyncMock,
    tmp_path: Path,
):
    """Test that images and PDF files are sent along with the instructions."""
    mock_completion.reply = "A door"
    (image := tmp_path / "door.jpg").write_bytes(b"image")
    (pdf := tmp_path / "manual.pdf").write_bytes(b"pdf")

    result = await _generate_with_files(
        hass, {image: "image/jpeg", pdf: "application/pdf"}
    )

    assert result["data"] == "A door"
    assert mock_completion.call_args.kwargs["messages"][1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Count the legs"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,aW1hZ2U="},
            },
            {
                "type": "file",
                "file": {
                    "filename": "manual.pdf",
                    "file_data": "data:application/pdf;base64,cGRm",
                },
            },
        ],
    }


@pytest.mark.parametrize(
    ("name", "mime_type", "error"),
    [
        ("song.mp3", "audio/mpeg", "Only images and PDF files"),
        ("missing.jpg", "image/jpeg", "Could not read attachment"),
    ],
)
async def test_generate_with_invalid_attachment(
    hass: HomeAssistant,
    ai_task_entry: MockConfigEntry,
    mock_completion: AsyncMock,
    tmp_path: Path,
    name: str,
    mime_type: str,
    error: str,
):
    """Test that unusable attachments raise an error before anything is sent."""
    with pytest.raises(HomeAssistantError, match=error):
        await _generate_with_files(hass, {tmp_path / name: mime_type})
    mock_completion.assert_not_called()


def test_adjust_schema_nested():
    """Test that nested objects and optional enums follow the strict rules."""
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"size": {"type": "string", "enum": ["s", "l"]}},
                },
            }
        },
        "required": ["items"],
    }
    _adjust_schema(schema)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["items"]["type"] == "array"
    assert schema["properties"]["items"]["items"] == {
        "type": "object",
        "properties": {
            "size": {"type": ["string", "null"], "enum": ["s", "l", None]}
        },
        "required": ["size"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "models", [["gpt-4o-mini", "other-model"], requests.ConnectionError("no models")]
)
async def test_subentry_flow(
    hass: HomeAssistant, config_entry: MockConfigEntry, models
):
    """Test adding and changing an AI task, with and without a model list."""
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    assert not hass.states.async_entity_ids("ai_task")

    with patch(
        "custom_components.custom_conversation.providers.LiteLLMProvider.get_supported_models",
        side_effect=[models, models],
    ):
        result = await hass.config_entries.subentries.async_init(
            (config_entry.entry_id, SUBENTRY_TYPE_AI_TASK),
            context={"source": SOURCE_USER},
        )
        assert result["type"] is FlowResultType.FORM
        assert result["step_id"] == "init"
        suggested = {
            str(key): key.description["suggested_value"]
            for key in result["data_schema"].schema
            if key.description
        }
        assert suggested == {
            CONF_MODEL: "gpt-4o-mini",
            CONF_MAX_TOKENS: DEFAULT_AI_TASK_MAX_TOKENS,
        }

        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {"name": "My task", CONF_MODEL: "custom", CONF_MAX_TOKENS: 500},
        )
        assert result["type"] is FlowResultType.CREATE_ENTRY
        await hass.async_block_till_done()

        # The entry is reloaded, so the entity is there right away
        assert hass.states.async_entity_ids("ai_task") == ["ai_task.my_task"]
        subentry = next(iter(config_entry.subentries.values()))
        assert subentry.title == "My task"
        assert subentry.data == {CONF_MODEL: "custom", CONF_MAX_TOKENS: 500}

        result = await config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )
        assert result["type"] is FlowResultType.FORM
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"], {CONF_MODEL: "other-model", CONF_MAX_TOKENS: 600}
        )
        assert result["type"] is FlowResultType.ABORT
        assert result["reason"] == "reconfigure_successful"
        await hass.async_block_till_done()

    subentry = config_entry.subentries[subentry.subentry_id]
    assert subentry.data == {CONF_MODEL: "other-model", CONF_MAX_TOKENS: 600}


async def test_subentry_flow_not_loaded(
    hass: HomeAssistant, config_entry: MockConfigEntry
):
    """Test that an AI task can't be added while the entry isn't loaded."""
    result = await hass.config_entries.subentries.async_init(
        (config_entry.entry_id, SUBENTRY_TYPE_AI_TASK), context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "entry_not_loaded"
