"""
Vector Store Factory

Factory pattern implementation for creating vector database instances.
Supports provider registration and configuration-based instantiation.
"""

import os
from collections.abc import Callable
from typing import Any

from ...config.logfire_config import get_logger
from .base_vector_store import BaseVectorStore

logger = get_logger(__name__)

# Module-level credential service for test compatibility
# Tests expect to be able to patch this attribute
credential_service = None


def get_default_credential_provider():
    """
    Get the default credential provider based on environment.

    This function implements proper dependency injection by importing
    credential_provider only when needed, avoiding hard coupling at module level.

    Returns:
        CredentialProvider: Default credential provider instance
    """
    from .credential_provider import create_credential_provider

    return create_credential_provider()


class VectorStoreFactory:
    """
    Factory for creating vector store instances based on configuration.

    Uses a registry pattern with decorators for provider registration
    and loads configuration from archon_settings table.
    """

    _providers: dict[str, type[BaseVectorStore]] = {}
    _default_provider = "supabase"

    @classmethod
    def register(cls, provider_name: str) -> Callable:
        """
        Decorator for registering vector store providers.

        Usage:
            @VectorStoreFactory.register("qdrant")
            class QdrantVectorAdapter(BaseVectorStore):
                pass

        Args:
            provider_name: Name of the provider (e.g., "supabase", "qdrant")

        Returns:
            Decorator function
        """

        def decorator(provider_class: type[BaseVectorStore]) -> type[BaseVectorStore]:
            if not issubclass(provider_class, BaseVectorStore):
                raise ValueError(f"Provider {provider_class} must inherit from BaseVectorStore")

            cls._providers[provider_name.lower()] = provider_class
            logger.info(f"Registered vector store provider: {provider_name}")
            return provider_class

        return decorator

    @classmethod
    def list_providers(cls) -> list[str]:
        """
        Get list of registered provider names.

        Returns:
            List of available provider names
        """
        return list(cls._providers.keys())

    @classmethod
    async def validate_all_providers_at_startup(cls, credential_provider=None) -> dict[str, dict[str, Any]]:
        """
        Validate configuration completeness for all providers at startup.

        This method validates configuration presence and completeness WITHOUT connectivity testing.
        Use this during application startup to fail fast on configuration issues.

        Args:
            credential_provider: Injected credential provider (optional)

        Returns:
            Dictionary mapping provider names to validation results:
            {
                "provider_name": {
                    "config_valid": bool,
                    "required_fields": list,
                    "missing_fields": list,
                    "error": str | None
                }
            }
        """
        if credential_provider is None:
            credential_provider = get_default_credential_provider()

        results = {}

        for provider_name in cls.list_providers():
            try:
                config = await cls._load_provider_specific_config(provider_name, credential_provider)
                validation_result = cls._validate_config_completeness(provider_name, config)
                results[provider_name] = validation_result

                if not validation_result["config_valid"]:
                    logger.warning(
                        f"Provider {provider_name} has incomplete configuration: {validation_result['missing_fields']}"
                    )
                else:
                    logger.info(f"Provider {provider_name} configuration validated successfully")

            except Exception as e:
                logger.error(f"Configuration validation failed for provider {provider_name}: {e}")
                results[provider_name] = {
                    "config_valid": False,
                    "required_fields": [],
                    "missing_fields": [],
                    "error": str(e),
                }

        return results

    @classmethod
    def _validate_config_completeness(cls, provider_name: str, config: dict[str, Any]) -> dict[str, Any]:
        """
        Validate configuration completeness without external connectivity.

        Args:
            provider_name: Name of the provider
            config: Configuration dictionary

        Returns:
            Validation result dictionary
        """
        required_fields = []
        missing_fields = []

        if provider_name == "supabase":
            required_fields = ["supabase_url", "supabase_key"]
        elif provider_name == "qdrant":
            required_fields = ["host", "port"]

        for field in required_fields:
            if not config.get(field):
                missing_fields.append(field)

        return {
            "config_valid": len(missing_fields) == 0,
            "required_fields": required_fields,
            "missing_fields": missing_fields,
            "error": None,
        }

    @classmethod
    async def _validate_provider_config(cls, provider_name: str, config: dict[str, Any]) -> None:
        """
        Validate provider configuration with connectivity tests.

        NOTE: This method is only used for startup validation and health checks.
        Runtime create() operations skip validation and assume config is valid.

        Args:
            provider_name: Name of the provider to validate
            config: Configuration dictionary

        Raises:
            ValueError: If configuration is invalid
            ConnectionError: If cannot connect to provider
        """
        if provider_name == "qdrant":
            qdrant_url = config.get("host", "localhost")
            qdrant_port = config.get("port", 6333)

            if not qdrant_url:
                raise ValueError("QDRANT_HOST required for Qdrant provider")

            # Enhanced connectivity test with comprehensive validation and timeout handling
            try:
                import aiohttp

                url = f"http://{qdrant_url}:{qdrant_port}/collections"
                # Increased timeout for more reliable validation
                timeout = aiohttp.ClientTimeout(total=10.0, connect=5.0, sock_read=3.0)

                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(url) as response:
                        if response.status not in [200, 404]:  # 404 is ok (no collections yet)
                            response_text = await response.text()
                            raise ConnectionError(f"Qdrant responded with status {response.status}: {response_text}")

                        # Validate response content for 200 status
                        if response.status == 200:
                            try:
                                response_data = await response.json()
                                if not isinstance(response_data, dict):
                                    raise ConnectionError("Qdrant returned invalid JSON response")
                            except Exception as json_error:
                                logger.error(f"Qdrant returned invalid response format: {json_error}", exc_info=True)
                                raise ConnectionError(
                                    f"Qdrant returned invalid response format: {json_error}"
                                ) from json_error

                logger.info(f"Qdrant connectivity validated: {qdrant_url}:{qdrant_port}")

            except TimeoutError as timeout_err:
                logger.error(f"Timeout connecting to Qdrant at {qdrant_url}:{qdrant_port} (10s timeout)", exc_info=True)
                raise ConnectionError(
                    f"Timeout connecting to Qdrant at {qdrant_url}:{qdrant_port} (10s timeout)"
                ) from timeout_err
            except Exception as e:
                if isinstance(e, ConnectionError):
                    raise  # Re-raise connection errors as-is
                logger.error(f"Cannot connect to Qdrant at {qdrant_url}:{qdrant_port}: {e}", exc_info=True)
                raise ConnectionError(f"Cannot connect to Qdrant at {qdrant_url}:{qdrant_port}: {e}") from e

        elif provider_name == "supabase":
            supabase_url = config.get("supabase_url")
            supabase_key = config.get("supabase_key")

            if not supabase_url or not supabase_key:
                raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_KEY required for Supabase provider")

            # Enhanced Supabase validation with connectivity test
            try:
                import aiohttp

                # Test Supabase connectivity with a simple health check
                health_url = f"{supabase_url.rstrip('/')}/health"
                timeout = aiohttp.ClientTimeout(total=10.0, connect=5.0)

                async with aiohttp.ClientSession(timeout=timeout) as session:
                    headers = {"apikey": supabase_key, "Authorization": f"Bearer {supabase_key}"}
                    async with session.get(health_url, headers=headers) as response:
                        if response.status not in [200, 404]:  # Some endpoints might not exist
                            logger.warning(f"Supabase health check returned {response.status}, but proceeding")

                logger.info(f"Supabase connectivity validated: {supabase_url}")

            except Exception as e:
                logger.error(f"Supabase connectivity validation failed: {e}", exc_info=True)
                raise ConnectionError(f"Cannot connect to Supabase: {e}") from e

    @classmethod
    async def create(
        cls, provider_name: str | None = None, credential_provider=None, **override_config
    ) -> BaseVectorStore:
        """
        Create a vector store instance based on configuration.

        Args:
            provider_name: Optional override for provider selection
            credential_provider: Injected credential provider (optional, uses default if None)
            **override_config: Optional configuration overrides

        Returns:
            Configured vector store instance

        Raises:
            ValueError: If provider not found or configuration invalid
            RuntimeError: If provider initialization fails
        """
        try:
            # Require credential provider injection for proper abstraction
            if credential_provider is None:
                # For backward compatibility, create default provider
                # NOTE: This should be avoided in production - inject provider instead
                credential_provider = get_default_credential_provider()

            # Load configuration from credential provider if not overridden
            if provider_name is None:
                provider_name = await cls._load_provider_config(credential_provider)

            provider_name = provider_name.lower()

            # Get provider class
            if provider_name not in cls._providers:
                available = ", ".join(cls._providers.keys())
                raise ValueError(f"Vector store provider '{provider_name}' not found. Available providers: {available}")

            provider_class = cls._providers[provider_name]

            # Load provider-specific configuration
            config = await cls._load_provider_specific_config(provider_name, credential_provider)
            config.update(override_config)  # Apply any overrides

            # Configuration assumed valid (validated at startup)
            # No runtime validation - startup validation ensures config is valid

            # Create and initialize provider instance
            instance = provider_class()

            # Connect with configuration
            success = await instance.connect(**config)
            if not success:
                raise RuntimeError(f"Failed to connect to {provider_name} vector store")

            logger.info(f"Successfully created {provider_name} vector store instance")
            return instance

        except Exception as e:
            logger.error(f"Failed to create vector store: {e}", exc_info=True)
            raise

    @classmethod
    async def _load_provider_config(cls, credential_provider=None) -> str:
        """
        Load the vector database provider setting from credential provider.

        Args:
            credential_provider: Credential provider instance (optional for backward compatibility)

        Returns:
            Provider name from configuration
        """
        # Support for backward compatibility with tests that use module-level credential_service
        if credential_provider is None:
            if credential_service is not None:
                credential_provider = credential_service
            else:
                # Fall back to default provider (should be injected in production)
                credential_provider = get_default_credential_provider()

        try:
            provider = await credential_provider.get_credential(
                "VECTOR_DATABASE_PROVIDER", cls._default_provider, decrypt=True
            )

            if isinstance(provider, str):
                return provider.lower()

            logger.warning(f"Invalid provider config type: {type(provider)}, using default")
            return cls._default_provider

        except Exception as e:
            logger.warning(f"Failed to load provider config: {e}, using default")
            return cls._default_provider

    @classmethod
    async def _load_provider_specific_config(cls, provider_name: str, credential_provider=None) -> dict[str, Any]:
        """
        Load provider-specific configuration from credential provider.

        Args:
            provider_name: Name of the provider to load config for
            credential_provider: Credential provider instance (optional for backward compatibility)

        Returns:
            Configuration dictionary for the provider
        """
        # Support for backward compatibility with tests that use module-level credential_service
        if credential_provider is None:
            if credential_service is not None:
                credential_provider = credential_service
            else:
                # Fall back to default provider (should be injected in production)
                credential_provider = get_default_credential_provider()
        config: dict[str, Any] = {}

        try:
            if provider_name == "supabase":
                # Supabase configuration (uses environment variables)
                config = {
                    "supabase_url": os.getenv("SUPABASE_URL"),
                    "supabase_key": os.getenv("SUPABASE_SERVICE_KEY"),
                }

                # Validate required Supabase settings
                if not config["supabase_url"] or not config["supabase_key"]:
                    raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set for Supabase provider")

            elif provider_name == "qdrant":
                # Load Qdrant configuration from credential provider
                await credential_provider.get_credentials_by_category("qdrant")

                config = {
                    "host": await credential_provider.get_credential("QDRANT_HOST", "localhost", decrypt=True),
                    "port": int(await credential_provider.get_credential("QDRANT_PORT", "6333", decrypt=True)),
                    "api_key": await credential_provider.get_credential("QDRANT_API_KEY", None, decrypt=True),
                    "collection_prefix": await credential_provider.get_credential(
                        "QDRANT_COLLECTION_PREFIX", "archon", decrypt=True
                    ),
                    "timeout": 30,  # Default timeout
                    "prefer_grpc": False,  # Use HTTP by default for simplicity
                }

                # Remove None values
                config = {k: v for k, v in config.items() if v is not None}

                logger.info(f"Loaded Qdrant config: host={config.get('host')}, port={config.get('port')}")

            else:
                logger.warning(f"No configuration loader for provider: {provider_name}")

        except Exception as e:
            logger.error(f"Failed to load {provider_name} configuration: {e}", exc_info=True)
            raise

        return config

    @classmethod
    def get_provider_info(cls, provider_name: str) -> dict[str, Any]:
        """
        Get information about a registered provider.

        Args:
            provider_name: Name of the provider

        Returns:
            Provider information dictionary
        """
        provider_name = provider_name.lower()

        if provider_name not in cls._providers:
            return {"error": f"Provider '{provider_name}' not found"}

        provider_class = cls._providers[provider_name]

        return {
            "name": provider_name,
            "class": provider_class.__name__,
            "module": provider_class.__module__,
            "registered": True,
        }


class VectorStoreHealthMonitor:
    """
    Separate health monitoring service for vector store providers.

    Provides optional connectivity validation separate from factory operations.
    Use for monitoring, debugging, and health checks without impacting factory performance.
    """

    @classmethod
    async def check_all_providers_health(cls, credential_provider=None) -> dict[str, dict[str, Any]]:
        """
        Check the health of all registered providers with connectivity testing.

        Args:
            credential_provider: Injected credential provider (optional)

        Returns:
            Dictionary mapping provider names to health status dictionaries.
            Each health status contains: status, connected, error (if unhealthy)
        """
        if credential_provider is None:
            credential_provider = get_default_credential_provider()

        results = {}

        for provider_name in VectorStoreFactory.list_providers():
            try:
                health_status = await cls.check_provider_health(provider_name, credential_provider)
                results[provider_name] = health_status
            except Exception as e:
                logger.error(f"Health check failed for provider {provider_name}: {e}", exc_info=True)
                results[provider_name] = {"status": "unhealthy", "connected": False, "error": str(e)}

        return results

    @classmethod
    async def check_provider_health(cls, provider_name: str, credential_provider=None) -> dict[str, Any]:
        """
        Check the health of a specific vector store provider with connectivity testing.

        Args:
            provider_name: Name of the provider to check
            credential_provider: Injected credential provider (optional)

        Returns:
            Health status dictionary with keys: status, connected, error (if unhealthy)
        """
        try:
            # Attempt to create the vector store instance
            instance = await VectorStoreFactory.create(provider_name, credential_provider)

            # Check if the instance is connected
            is_connected = getattr(instance, "connected", False)

            # Clean up the instance if it has a disconnect method
            if hasattr(instance, "disconnect"):
                try:
                    await instance.disconnect()
                except Exception as cleanup_error:
                    logger.warning(f"Error during health check cleanup: {cleanup_error}")

            return {"status": "healthy" if is_connected else "unhealthy", "connected": is_connected}

        except Exception as e:
            logger.error(f"Vector store health check failed for {provider_name}: {e}", exc_info=True)
            return {"status": "unhealthy", "connected": False, "error": str(e)}


# Convenience function for getting the default vector store
async def get_default_vector_store(credential_provider=None) -> BaseVectorStore:
    """
    Get the default vector store instance based on configuration.

    Args:
        credential_provider: Injected credential provider (optional)

    Returns:
        Default vector store instance
    """
    return await VectorStoreFactory.create(credential_provider=credential_provider)


# Convenience function for checking vector store health (delegates to health monitor)
async def check_vector_store_health(provider_name: str | None = None, credential_provider=None) -> dict[str, Any]:
    """
    Check the health of a vector store provider.

    DEPRECATED: Use VectorStoreHealthMonitor.check_provider_health() directly.
    This function is maintained for backward compatibility only.

    Args:
        provider_name: Optional provider name to check (uses default if None)
        credential_provider: Injected credential provider (optional)

    Returns:
        Health status dictionary with keys: status, connected, error (if unhealthy)
    """
    if provider_name is None:
        # For backward compatibility, check default provider
        if credential_provider is None:
            credential_provider = get_default_credential_provider()
        provider_name = await VectorStoreFactory._load_provider_config(credential_provider)

    return await VectorStoreHealthMonitor.check_provider_health(provider_name, credential_provider)
