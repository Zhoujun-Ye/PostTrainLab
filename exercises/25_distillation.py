"""25. OPD on fixed student prefixes and domain-routed teacher scores."""

from torch import Tensor


def opd_reverse_kl(student_logits: Tensor, teacher_logits: Tensor, mask: Tensor) -> Tensor:
    """Exact local KL(student || teacher) over the vocabulary, mean over valid tokens.

    Both logits [B, T, V] are aligned at the same student-generated prefixes;
    there is no causal shift. mask is bool [B, T] with at least one valid token.
    Freeze the teacher, not the student distribution.
    """
    raise NotImplementedError("TODO 25a: OPD reverse KL")


def mopd_token_advantages(old: Tensor, teacher: Tensor, teacher_ids: Tensor, mask: Tensor) -> Tensor:
    """Return detached [B, T] sampled-token teacher minus old student gaps.

    old is [B, T], teacher is [B, D, T] with D teacher scores per row, and
    integer teacher_ids [B] select one teacher per row. bool mask [B, T]
    excludes all non-action tokens. Do not average teachers or backpropagate.
    This is a local update weight, not the exact sequence-KL gradient.
    """
    raise NotImplementedError("TODO 25b: MOPD routed token advantages")


def opd_token_advantages(old: Tensor, teacher: Tensor, mask: Tensor) -> Tensor:
    """Return detached local OPD weights [B, T] for sampled action tokens.

    Inputs are old student and frozen teacher token log-probs at the same
    student prefixes, and bool action mask. Use the teacher-student gap,
    not reward-to-go; non-actions are zero. No gradient into either input.
    """
    raise NotImplementedError("TODO 25c: OPD sampled-token advantages")


def opd_sequence_advantages(old: Tensor, teacher: Tensor, mask: Tensor) -> Tensor:
    """Detached [B,T] return-to-go for the sequence reverse-KL ascent update.

    Sum local teacher-minus-student gaps from t onward on fresh student
    trajectories. Skip observations without ending the trace; zero them.
    """
    raise NotImplementedError("TODO 25d: sequence OPD credit")


def hybrid_advantages(outcome: Tensor, local: Tensor, mask: Tensor, weight: float) -> Tensor:
    """Detached [B,T] RLVR + weight * local OPD credit on actions, zero elsewhere.

    outcome [B] is already centered. local and bool mask are [B,T].
    """
    raise NotImplementedError("TODO 25e: hybrid OPD and RLVR")
