from datetime import datetime, timedelta
from typing import TYPE_CHECKING, NamedTuple, Optional

from sqlalchemy.ext.asyncio import AsyncSession
from strawberry.relay import GlobalID
from typing_extensions import assert_never

from phoenix.db import models
from phoenix.db.types.agent_session_config import AgentBuiltinProviderConfig
from phoenix.db.types.model_provider import ModelProvider
from phoenix.server.agents.exceptions import ProviderNotFoundError
from phoenix.server.agents.model_selection import (
    AgentModelSelection,
    BuiltInProviderModelSelection,
    CustomProviderModelSelection,
)
from phoenix.server.api.types.node import from_global_id_with_expected_type

if TYPE_CHECKING:
    from phoenix.db.models import GenerativeModelSDK

TURN_LOCK_STALENESS = timedelta(seconds=60)
"""How long after its last heartbeat a turn lock is considered abandoned."""


def get_otel_session_id(*, project_name: str, agent_session_rowid: int) -> str:
    agent_session_gid = GlobalID(type_name="AgentSession", node_id=str(agent_session_rowid))
    return f"{project_name}:{agent_session_gid}"


def is_turn_active(heartbeat_at: Optional[datetime], *, now: datetime) -> bool:
    """Whether a turn with a live (non-stale) heartbeat holds the session's lock.

    Shared by the REST session read and the GraphQL ``AgentSession`` type so
    every surface derives the busy state from one definition.
    """
    return heartbeat_at is not None and heartbeat_at >= now - TURN_LOCK_STALENESS


def model_provider_from_generative_model_sdk(
    sdk: "GenerativeModelSDK",
) -> ModelProvider:
    if sdk == "openai":
        return ModelProvider.OPENAI
    if sdk == "azure_openai":
        return ModelProvider.AZURE_OPENAI
    if sdk == "anthropic":
        return ModelProvider.ANTHROPIC
    if sdk == "google_genai":
        return ModelProvider.GOOGLE
    if sdk == "aws_bedrock":
        return ModelProvider.AWS
    assert_never(sdk)


class AgentModelRouting(NamedTuple):
    """Values for the four model-routing columns on ``agent_sessions``."""

    model_provider: ModelProvider
    model_name: str
    custom_provider_id: Optional[int]
    builtin_provider: Optional[AgentBuiltinProviderConfig]


async def resolve_model_routing(
    session: AsyncSession,
    model: AgentModelSelection,
) -> AgentModelRouting:
    """Resolve a request's model selection into routing column values.

    Raises ``ProviderNotFoundError`` when a custom selection references a
    provider that does not exist.
    """
    if isinstance(model, CustomProviderModelSelection):
        try:
            provider_id = from_global_id_with_expected_type(
                GlobalID.from_id(model.provider_id),
                models.GenerativeModelCustomProvider.__name__,
            )
        except ValueError as exc:
            raise ProviderNotFoundError("Custom provider not found.") from exc
        provider = await session.get(models.GenerativeModelCustomProvider, provider_id)
        if provider is None:
            raise ProviderNotFoundError("Custom provider not found.")
        return AgentModelRouting(
            model_provider=model_provider_from_generative_model_sdk(provider.sdk),
            model_name=model.model_name,
            custom_provider_id=provider.id,
            builtin_provider=None,
        )
    if isinstance(model, BuiltInProviderModelSelection):
        return AgentModelRouting(
            model_provider=model.provider,
            model_name=model.model_name,
            custom_provider_id=None,
            builtin_provider=AgentBuiltinProviderConfig(
                openai_api_type=model.openai_api_type,
            ),
        )
    assert_never(model)


async def stamp_session_model(
    session: AsyncSession,
    *,
    agent_session: models.AgentSession,
    model: AgentModelSelection,
) -> AgentModelSelection:
    """Persist the model selected for an existing session and return the
    selection actually in effect.

    A custom selection whose provider no longer exists is not an error: the
    session falls back to the built-in provider recorded in its
    ``model_provider`` and ``model_name`` columns.
    """
    try:
        routing = await resolve_model_routing(session, model)
    except ProviderNotFoundError:
        routing = AgentModelRouting(
            model_provider=agent_session.model_provider,
            model_name=agent_session.model_name,
            custom_provider_id=None,
            builtin_provider=AgentBuiltinProviderConfig(),
        )
    agent_session.model_provider = routing.model_provider
    agent_session.model_name = routing.model_name
    agent_session.custom_provider_id = routing.custom_provider_id
    agent_session.builtin_provider = routing.builtin_provider
    return get_agent_session_model(agent_session)


def get_agent_session_model(
    agent_session: models.AgentSession,
) -> AgentModelSelection:
    """Return the model selection in effect for a session.

    A session whose custom provider was deleted (``custom_provider_id`` was
    set NULL by the foreign key) falls back to the built-in provider recorded
    in its ``model_provider`` and ``model_name`` columns.
    """
    if agent_session.builtin_provider is not None:
        return BuiltInProviderModelSelection(
            provider_type="builtin",
            provider=agent_session.model_provider,
            model_name=agent_session.model_name,
            openai_api_type=agent_session.builtin_provider.openai_api_type,
        )
    if agent_session.custom_provider_id is not None:
        return CustomProviderModelSelection(
            provider_type="custom",
            provider_id=str(
                GlobalID(
                    models.GenerativeModelCustomProvider.__name__,
                    str(agent_session.custom_provider_id),
                )
            ),
            model_name=agent_session.model_name,
        )
    return BuiltInProviderModelSelection(
        provider_type="builtin",
        provider=agent_session.model_provider,
        model_name=agent_session.model_name,
    )
