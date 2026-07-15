"""
The application version for Iriath Grid itself - distinct from the wire
protocol (see GRID_PROTOCOL.md TODO on an eventual protocol version field,
which this does NOT attempt to solve). This is what the update system
(master/update/, worker/update/, common/update/) compares against release
tags to decide whether a newer build exists.

Bumped by scripts/cut_release.py as part of cutting a release - not meant
to be edited by hand mid-development.
"""
import re
from dataclasses import dataclass

CURRENT_VERSION = "0.1.0"

_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>[0-9A-Za-z.-]+))?$"
)


@dataclass(frozen=True, order=False)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: str = ""  # "" means a stable release; anything else (e.g. "rc1") is a prerelease

    @property
    def is_prerelease(self) -> bool:
        return self.prerelease != ""

    def _cmp_key(self):
        # A prerelease sorts BEFORE its corresponding stable release
        # (1.0.0-rc1 < 1.0.0), matching SemVer 2.0.0 precedence rules for
        # the simple case this project needs (no numeric-vs-alnum
        # subfield comparison - prerelease strings compare lexically,
        # which is sufficient for the "rc1", "beta2" style tags this repo
        # will actually cut).
        return (self.major, self.minor, self.patch, self.prerelease == "", self.prerelease)

    def __lt__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return self._cmp_key() < other._cmp_key()

    def __le__(self, other):
        return self == other or self < other

    def __gt__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return other < self

    def __ge__(self, other):
        return self == other or self > other

    def __str__(self):
        base = f"{self.major}.{self.minor}.{self.patch}"
        return f"{base}-{self.prerelease}" if self.prerelease else base


def parse_version(s: str) -> Version:
    """Raises ValueError on anything that isn't a valid (optionally
    'v'-prefixed) SemVer core version - callers must not guess a version
    for a string that fails to parse; an update source that returns a
    malformed tag should be treated as untrustworthy, not coerced."""
    m = _SEMVER_RE.match(s.strip())
    if not m:
        raise ValueError(f"not a valid semantic version: {s!r}")
    return Version(int(m.group("major")), int(m.group("minor")), int(m.group("patch")),
                    m.group("prerelease") or "")


def current_version() -> Version:
    return parse_version(CURRENT_VERSION)


def is_newer(candidate: str, baseline: str = CURRENT_VERSION) -> bool:
    """True if `candidate` is a strictly newer version than `baseline`.
    Malformed candidates are never "newer" - they're not a version at all."""
    try:
        return parse_version(candidate) > parse_version(baseline)
    except ValueError:
        return False
