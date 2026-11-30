from dataclasses import dataclass, field

@dataclass(frozen=True)
class Candidate:
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class Rejection:
    model: str
    reason: str


@dataclass
class RoutingDecision:
    capability: str
    tier: str
    ranked: list[Candidate]  # cheapest first; ranked[0] is the primary
    rejected: list[Rejection] = field(default_factory=list)

    @property
    def selected(self) -> Candidate:
        return self.ranked[0]

    @property
    def fallbacks(self) -> list[Candidate]:
        return self.ranked[1:]
