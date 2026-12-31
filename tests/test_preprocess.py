"""Tests for Phase 1 data loading and text preprocessing (src/preprocess.py)."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_text, load_data, summarize_dataset


class TestCleanText:
    """Unit tests for clean_text()."""

    def test_missing_values_return_empty_string(self):
        assert clean_text(None) == ""
        assert clean_text(float("nan")) == ""

    def test_strips_html_tags_and_entities(self):
        raw = "  <p><b>Hello</b>&nbsp;World!</p>  "
        assert clean_text(raw) == "hello world!"

    def test_removes_script_and_style_blocks(self):
        raw = "<script>alert('xss')</script><style>body{color:red}</style><p>Data &amp; AI</p>"
        assert clean_text(raw) == "data & ai"

    def test_strips_entity_encoded_html_tags(self):
        raw = "&lt;b&gt;Bold&lt;/b&gt;   Role"
        assert clean_text(raw) == "bold role"

    def test_replaces_tags_and_breaks_with_spaces(self):
        raw = "Line1<br>Line2\n\tLine3"
        assert clean_text(raw) == "line1 line2 line3"

    def test_preserves_comparison_symbols(self):
        raw = "Salary < 50k and > 20k"
        assert clean_text(raw) == "salary < 50k and > 20k"


class TestLoadData:
    """Unit tests for load_data() and summarize_dataset()."""

    @pytest.fixture(autouse=True)
    def _require_pandas(self):
        pytest.importorskip("pandas")

    def test_combines_cleans_and_deduplicates_rows(self, tmp_path):
        csv_file = tmp_path / "jobs.csv"
        csv_file.write_text(
            "title,company_profile,description,requirements,benefits,fraudulent\n"
            '"<p>Python Dev</p>","Acme","Build &amp; test APIs","3 yrs Python","Health",0\n'
            '"<p>python   dev</p>","acme","build & test apis","3 yrs python","health",0\n'
            '"Work from home",,"Pay <b>registration fee</b>&nbsp;now!","No experience",,1\n'
            '"","","","","",0\n',
            encoding="utf-8",
        )

        clean_df, stats = summarize_dataset(csv_file)

        assert list(clean_df.columns) == ["text", "fraudulent"]
        assert len(clean_df) == 2
        assert stats["raw_rows"] == 4
        assert stats["empty_text_dropped"] == 1
        assert stats["duplicates_removed"] == 1
        assert stats["genuine_count"] == 1
        assert stats["fake_count"] == 1
        assert "<b>" not in clean_df.loc[1, "text"]
        assert "registration fee" in clean_df.loc[1, "text"]

    def test_missing_file_raises_file_not_found(self, tmp_path):
        missing = tmp_path / "does_not_exist.csv"
        with pytest.raises(FileNotFoundError, match="fake_job_postings.csv"):
            load_data(missing)

    def test_missing_required_column_raises_value_error(self, tmp_path):
        csv_file = tmp_path / "bad_cols.csv"
        csv_file.write_text(
            "title,description,fraudulent\n"
            '"Dev","Write code",0\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Missing required column"):
            load_data(csv_file)

    def test_invalid_target_label_raises_value_error(self, tmp_path):
        csv_file = tmp_path / "bad_target.csv"
        csv_file.write_text(
            "title,company_profile,description,requirements,benefits,fraudulent\n"
            '"Dev","Acme","Code","Python","Health",2\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="only 0 and 1"):
            load_data(csv_file)
