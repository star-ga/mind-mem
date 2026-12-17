"""P7604: the exact alpha boundary, the floor boundary, the count guards and the margin-file rules."""

from __future__ import annotations

from fractions import Fraction

import pytest

from mind_mem.bench import ab_stats
from mind_mem.bench.ab_margins import MarginError, load_margins
from mind_mem.bench.ab_stats import (
    MAX_PAIRS,
    mcnemar_exact,
    noninferiority_p_value,
    smallest_noninferior_discordant,
    smallest_significant_discordant,
    summarise_noninferiority,
)
from tests.test_ab_noninferiority import ALPHA, DELTA, margins_file, pairs

#: At delta 9/10 one discordant win has p = 1 - (1 + 9/10) / 2 = 1/20: exactly alpha.
EDGE_DELTA = Fraction(9, 10)


# --- p equal to alpha counts as significant ------------------------------------------------------


def test_one_win_at_delta_nine_tenths_has_p_exactly_alpha():
    assert noninferiority_p_value(1, 0, EDGE_DELTA) == ALPHA


def test_a_p_value_equal_to_alpha_is_non_inferior():
    result = summarise_noninferiority(pairs(1, 0), EDGE_DELTA, ALPHA)
    assert (result.verdict, result.min_discordant_for_noninferiority) == ("non_inferior", 1)
    assert result.note == "1 discordant pair(s) split 1/0; p=0.0500 excludes a loss of 0.9 or more."


def test_the_floor_is_the_count_whose_p_value_equals_alpha():
    assert smallest_noninferior_discordant(EDGE_DELTA, ALPHA) == 1
    assert smallest_noninferior_discordant(EDGE_DELTA, ALPHA - Fraction(1, 10**6)) == 2


def test_a_p_value_above_alpha_at_the_floor_is_not_excluded():
    result = summarise_noninferiority(pairs(1, 1), EDGE_DELTA, ALPHA)
    assert result.p_value == Fraction(39, 400)
    assert result.verdict == "inferiority_not_excluded"


def test_the_two_sided_floor_also_counts_p_equal_to_alpha():
    # A perfect split of 5 has p = 2 / 32 = 1/16; at alpha 1/16 the floor is 5, not 6.
    assert mcnemar_exact(5, 0) == Fraction(1, 16)
    assert smallest_significant_discordant(Fraction(1, 16)) == 5


# --- the count guards, shared by both exact tests --------------------------------------------------


@pytest.mark.parametrize("test", [mcnemar_exact, lambda m, c: noninferiority_p_value(m, c, DELTA)])
def test_more_pairs_than_the_guard_are_refused(test):
    with pytest.raises(ValueError, match="exceeds the 100000 guard"):
        test(MAX_PAIRS + 1, 0)


@pytest.mark.parametrize("test", [mcnemar_exact, lambda m, c: noninferiority_p_value(m, c, DELTA)])
def test_the_guard_value_itself_is_accepted(test):
    assert 0 <= test(MAX_PAIRS, 0) <= 1


def test_an_even_split_above_the_guard_is_refused_too():
    with pytest.raises(ValueError, match="guard"):
        mcnemar_exact(MAX_PAIRS, MAX_PAIRS)


@pytest.mark.parametrize("counts", [(-1, 3), (3, -1)])
@pytest.mark.parametrize("test", [mcnemar_exact, lambda m, c: noninferiority_p_value(m, c, DELTA)])
def test_a_negative_count_is_refused(test, counts):
    with pytest.raises(ValueError, match="cannot be negative"):
        test(*counts)


def test_a_negative_count_with_a_larger_positive_one_is_refused():
    # The sum is positive here, so only the per-count check refuses it.
    with pytest.raises(ValueError, match="cannot be negative"):
        noninferiority_p_value(5, -1, DELTA)


def test_the_guard_reads_the_module_bound(monkeypatch):
    monkeypatch.setattr(ab_stats, "MAX_PAIRS", 10)
    with pytest.raises(ValueError, match="exceeds the 10 guard"):
        noninferiority_p_value(6, 5, DELTA)


# --- the margin file -------------------------------------------------------------------------------


@pytest.mark.parametrize("reason", ['""', '"   "', "3"])
def test_a_blank_or_non_text_reason_is_refused(tmp_path, reason):
    with pytest.raises(MarginError, match="needs a one-line reason"):
        load_margins(margins_file(tmp_path, f'[repo_tasks]\ndelta = "3/100"\nreason = {reason}\n'))


@pytest.mark.parametrize("delta", ["1", "0", "-1/10", "3/2", "1/1"])
def test_a_delta_outside_the_open_unit_interval_is_a_margin_error(tmp_path, delta):
    with pytest.raises(MarginError, match="strictly between 0 and 1"):
        load_margins(margins_file(tmp_path, f'[repo_tasks]\ndelta = "{delta}"\nreason = "r"\n'))


@pytest.mark.parametrize("delta", ["99/100", "1/1000"])
def test_a_delta_just_inside_the_interval_loads(tmp_path, delta):
    loaded = load_margins(margins_file(tmp_path, f'[repo_tasks]\ndelta = "{delta}"\nreason = "r"\n'))
    assert loaded.entries["repo_tasks"].delta == Fraction(delta)


@pytest.mark.parametrize("text", ["repo_tasks = 3\n", 'repo_tasks = "3/100"\n', "repo_tasks = [1, 2]\n"])
def test_an_entry_that_is_not_a_table_is_a_margin_error(tmp_path, text):
    with pytest.raises(MarginError, match="must be a table"):
        load_margins(margins_file(tmp_path, text))


@pytest.mark.parametrize("delta", ["abc", "1/0"])
def test_a_delta_that_is_not_a_fraction_is_a_margin_error(tmp_path, delta):
    with pytest.raises(MarginError, match="is not a fraction"):
        load_margins(margins_file(tmp_path, f'[repo_tasks]\ndelta = "{delta}"\nreason = "r"\n'))


def test_the_reason_is_stored_stripped(tmp_path):
    loaded = load_margins(margins_file(tmp_path, '[repo_tasks]\ndelta = "3/100"\nreason = "  three points  "\n'))
    assert loaded.entries["repo_tasks"].reason == "three points"


@pytest.mark.parametrize("raw", [b"[repo_tasks\n", b"\xff\xfe"])
def test_an_unreadable_margin_file_is_a_margin_error(tmp_path, raw):
    path = tmp_path / "margins.toml"
    path.write_bytes(raw)
    with pytest.raises(MarginError, match="cannot read margin file"):
        load_margins(str(path))
