"""Settings that an admin changes while the gateway runs.

The YAML file and the environment give the first values. A change of the
admin API goes on top of them, applies to the next request and stays in the
state file. No change needs a restart.
"""

from __future__ import annotations

from urllib.parse import urlparse

from .config import EgressConfig, GatewayConfig, ModelAlias, ProviderConfig
from .errors import GatewayError
from .models import AddedModel, AddedProvider, GatewayState
from .state import StateFile
from .vault import KeyVault


class LiveSettings:
    # Names of the computer that the gateway runs on.
    THIS_COMPUTER = (
        "host.docker.internal",
        "gateway.docker.internal",
        "localhost",
        "127.0.0.1",
        "::1",
    )
    SCHEMES = ("http", "https")

    def __init__(
        self, config: GatewayConfig, state: StateFile, vault: KeyVault
    ) -> None:
        self.config = config
        self._file = state
        self._vault = vault
        self._first = config.model_copy(deep=True)
        self.state = GatewayState()
        self.reload()

    # ------------------------------------------------------------- state

    def reload(self) -> bool:
        """Applies the state file when it changed; another replica can write it."""
        if not self._file.changed():
            return False
        self.state = self._file.load()
        self._apply()
        return True

    def _save(self, **changes: object) -> None:
        self.state = self.state.model_copy(update=changes)
        self._file.save(self.state)
        self._apply()

    def _apply(self) -> None:
        first, state = self._first, self.state
        added = {
            name: ProviderConfig(
                kind="openai_compat",
                base_url=item.base_url,
                # A vLLM or LM Studio on this computer: no text leaves it.
                local=self.on_this_computer(item.base_url),
                added=True,
            )
            for name, item in state.providers.items()
            if name not in first.providers
        }
        wanted = {**first.providers, **added}
        for name in [name for name in self.config.providers if name not in wanted]:
            del self.config.providers[name]
        for name, provider in wanted.items():
            # The adapters keep a reference: change the object, do not replace it.
            current = self.config.providers.setdefault(name, provider.model_copy())
            current.base_url = provider.base_url
            current.local = provider.local
            current.stored_key = self._key_of(name)
        if name := self.ollama_name():
            if state.ollama_url:
                current = self.config.providers[name]
                current.base_url = state.ollama_url
                current.local = self.on_this_computer(state.ollama_url)
        self.config.models = {
            **first.models,
            **{
                alias: ModelAlias(provider=item.provider, model=item.model)
                for alias, item in state.models.items()
                if item.provider in wanted
            },
        }
        self.config.egress = EgressConfig(
            mode=state.egress_mode or first.egress.mode,
            allowlist=(
                first.egress.allowlist if state.allowlist is None else state.allowlist
            ),
        )

    def _key_of(self, provider: str) -> str | None:
        token = self.state.keys.get(provider)
        return self._vault.decrypt(token) if token else None

    # ------------------------------------------------------------- egress

    def set_egress(self, mode: str | None, allowlist: list[str] | None) -> None:
        changes: dict[str, object] = {}
        if mode is not None and mode != self.config.egress.mode:
            if self.config.egress_locked:
                raise GatewayError(
                    409, "egress_locked", "EGRESS_LOCKED keeps the egress mode."
                )
            changes["egress_mode"] = mode
        if allowlist is not None:
            changes["allowlist"] = self._hosts(allowlist)
        self._save(**changes)

    @staticmethod
    def _hosts(hosts: list[str]) -> list[str]:
        return sorted({host.strip().lower() for host in hosts if host.strip()})

    # ------------------------------------------------------------- provider keys

    def set_key(self, provider: str, key: str | None) -> None:
        """Stores the key encrypted. None: the key of the environment, if any."""
        self.provider(provider)
        keys = {k: v for k, v in self.state.keys.items() if k != provider}
        if key:
            keys[provider] = self._vault.encrypt(key)
        self._save(keys=keys)

    def key_source(self, provider: str) -> str:
        """Where the key comes from: app, env or none."""
        config = self.provider(provider)
        if config.stored_key is not None:
            return "app"
        return "env" if config.api_key else "none"

    def provider(self, name: str) -> ProviderConfig:
        provider = self.config.providers.get(name)
        if provider is None:
            raise GatewayError(404, "provider_not_found", f"Unknown provider '{name}'.")
        return provider

    # ------------------------------------------------------------- servers and models

    def add_provider(self, name: str, base_url: str) -> None:
        """Adds or changes an OpenAI-compatible server."""
        if name in self._first.providers:
            raise GatewayError(
                409, "provider_exists", f"Provider '{name}' is in the gateway file."
            )
        url = self.clean_url(base_url)
        self._save(
            providers={**self.state.providers, name: AddedProvider(base_url=url)}
        )

    def remove_provider(self, name: str) -> None:
        """Removes an added server, with its key and its models."""
        if name not in self.state.providers:
            raise GatewayError(
                404, "provider_not_found", f"'{name}' is not a server that you added."
            )
        self._save(
            providers={k: v for k, v in self.state.providers.items() if k != name},
            keys={k: v for k, v in self.state.keys.items() if k != name},
            models={k: v for k, v in self.state.models.items() if v.provider != name},
        )

    def add_model(self, alias: str, provider: str, model: str) -> None:
        self.provider(provider)
        if alias in self._first.models:
            raise GatewayError(
                409, "model_exists", f"Model '{alias}' is in the gateway file."
            )
        added = AddedModel(provider=provider, model=model)
        self._save(models={**self.state.models, alias: added})

    def remove_model(self, alias: str) -> None:
        if alias not in self.state.models:
            raise GatewayError(
                404, "model_not_found", f"'{alias}' is not a model that you added."
            )
        self._save(models={k: v for k, v in self.state.models.items() if k != alias})

    # ------------------------------------------------------------- Ollama

    def ollama_name(self) -> str | None:
        """The Ollama provider that the labs and the studio use."""
        for name in (self._first.default_provider, *self._first.providers):
            provider = self._first.providers.get(name)
            if provider is not None and provider.kind == "ollama":
                return name
        return None

    def ollama_candidates(self) -> list[str]:
        """The addresses where an Ollama of this computer can answer."""
        name = self.ollama_name()
        urls = [self.config.providers[name].base_url] if name else []
        if name:
            urls.append(self._first.providers[name].base_url)
        urls += ["http://host.docker.internal:11434", "http://localhost:11434"]
        return list(dict.fromkeys(url for url in urls if url))

    def set_ollama(self, url: str | None) -> None:
        """Sends the Ollama calls to ``url``. None: back to the first address."""
        if url is None:
            self._save(ollama_url=None)
            return
        url = self.clean_url(url)
        if self.on_this_computer(url):
            self._save(ollama_url=url)
            return
        # Another computer: the text leaves this one, so egress decides.
        if self.config.egress.mode == "local-only":
            raise GatewayError(
                409,
                "egress_blocked",
                "This address is another computer, and the egress mode is "
                "local-only. Change the mode to allowlist first.",
            )
        host = urlparse(url).hostname or ""
        allowlist = self._hosts([*self.config.egress.allowlist, host])
        self._save(ollama_url=url, allowlist=allowlist)

    def on_this_computer(self, url: str) -> bool:
        name = self.ollama_name()
        first = self._first.providers[name] if name else None
        if first is not None and first.local and first.base_url == url:
            return True
        return (urlparse(url).hostname or "") in self.THIS_COMPUTER

    @classmethod
    def clean_url(cls, url: str) -> str:
        """The address without a last slash. 422 when it is not usable."""
        url = url.strip().rstrip("/")
        parts = urlparse(url)
        try:
            port_ok = parts.port is None or parts.port > 0
        except ValueError:
            port_ok = False
        usable = (
            parts.scheme in cls.SCHEMES
            and bool(parts.hostname)
            and port_ok
            and not (parts.username or parts.password or parts.query or parts.fragment)
        )
        if not usable:
            raise GatewayError(
                422,
                "bad_address",
                "Give an address such as http://192.168.1.20:11434, "
                "without a user name or a query.",
            )
        return url
