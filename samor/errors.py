"""Exceptions raised by the SAMoR loaders."""


class SamorError(Exception):
    """Base class."""


class WeightNotFoundError(SamorError):
    """A registered checkpoint file could not be located."""


class ChecksumError(SamorError):
    """A checkpoint file does not have the registered SHA-256."""


class IncompatibleCheckpointError(SamorError):
    """Tokenizer / generator / family / anchor / cache combination that must not be used together.

    ``reasons`` lists every failed check (registry pairing, family, root-slot count, tokenizer fingerprint, anchor convention)."""

    def __init__(self, message, reasons=None):
        self.reasons = list(reasons or [])
        if self.reasons:
            message = message + '\n  - ' + '\n  - '.join(self.reasons)
        super().__init__(message)


class MalformedCheckpointError(IncompatibleCheckpointError):
    """A checkpoint file cannot be read as a SAMoR checkpoint (truncated, not a PyTorch archive, missing config / state)."""


class UnsupportedConfigError(SamorError):
    """A checkpoint / model config uses an option that is not part of the release."""


class PendingWeightError(SamorError):
    """The registry entry exists but its checkpoint has not been produced/registered yet."""


class LengthError(SamorError, ValueError):
    """A requested duration is not an integer frame count inside the config's supported range (nothing is clipped or re-timed)."""
