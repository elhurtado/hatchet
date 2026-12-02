from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class ComputeBafArmResult:
    n_snps: int
    cov: float
    baf: float
    alpha: int
    beta: int
