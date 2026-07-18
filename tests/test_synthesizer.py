"""Test Synthesizer V4: JSON parsing, template rendering, report building, fallback."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from conclave.protocol import (
    SynthesisConsensus,
    SynthesisDivergence,
    SynthesisInsight,
    SynthesisReport,
    SynthesisStatus,
)
from conclave.synthesizer import Synthesizer, DEFAULT_SYNTHESIS_TEMPLATE, RETRY_TEMPLATE


class TestParseJson:
    """Tests for _parse_json 4-layer fallback."""

    def setup_method(self):
        self.synth = Synthesizer(judge_agent=None)

    def test_layer1_direct_json(self):
        text = '{"executive_summary": "hello", "consensus": [], "divergences": [], "insights": []}'
        result = self.synth._parse_json(text)
        assert result is not None
        assert result["executive_summary"] == "hello"

    def test_layer2_markdown_code_block(self):
        text = '''Here is my analysis:
```json
{"executive_summary": "test", "consensus": [], "divergences": [], "insights": []}
```
Done.'''
        result = self.synth._parse_json(text)
        assert result is not None
        assert result["executive_summary"] == "test"

    def test_layer2_code_block_no_lang(self):
        text = '''```
{"executive_summary": "simple", "consensus": [], "divergences": [], "insights": []}
```'''
        result = self.synth._parse_json(text)
        assert result is not None
        assert result["executive_summary"] == "simple"

    def test_layer3_brace_extraction(self):
        text = 'Extra text before {"executive_summary": "found", "consensus": [], "divergences": [], "insights": []} trailing text'
        result = self.synth._parse_json(text)
        assert result is not None
        assert result["executive_summary"] == "found"

    def test_layer4_trailing_comma_cleanup(self):
        text = '{"executive_summary": "test", "consensus": [{"point": "p", "agreed_by": ["a", "b"], "confidence": "high",},], "divergences": [], "insights": [],}'
        result = self.synth._parse_json(text)
        assert result is not None
        assert result["executive_summary"] == "test"
        assert len(result["consensus"]) == 1

    def test_layer4_trailing_comma_in_array(self):
        text = '{"executive_summary": "x", "consensus": [], "divergences": [], "insights": [1, 2,]}'
        result = self.synth._parse_json(text)
        assert result is not None
        assert result["executive_summary"] == "x"

    def test_parse_empty_text(self):
        result = self.synth._parse_json("")
        assert result is None

    def test_parse_none_text(self):
        result = self.synth._parse_json(None)
        assert result is None

    def test_parse_complete_garbage(self):
        result = self.synth._parse_json("This is not JSON at all, just random text.")
        assert result is None

    def test_parse_truncated_json(self):
        text = '{"executive_summary": "unfinished'  # missing closing brace
        result = self.synth._parse_json(text)
        assert result is None


class TestBuildReport:
    """Tests for _build_report and related builders."""

    def setup_method(self):
        self.synth = Synthesizer(judge_agent=None)

    def test_build_report_full(self):
        data = {
            "executive_summary": "All good",
            "consensus": [
                {"point": "Use Redis", "agreed_by": ["a", "b"], "confidence": "high"}
            ],
            "divergences": [
                {
                    "point": "Which lib",
                    "positions": {"a": "redis-py", "b": "aredis"},
                    "critical": True,
                }
            ],
            "insights": [
                {"point": "Unique idea", "provider_name": "c", "category": "perf"}
            ],
        }
        report = self.synth._build_report(data, SynthesisStatus.SUCCESS)
        assert report.status == SynthesisStatus.SUCCESS
        assert report.executive_summary == "All good"
        assert len(report.consensus) == 1
        assert report.consensus[0].confidence == "high"
        assert report.consensus[0].agreed_by == ["a", "b"]
        assert len(report.divergences) == 1
        assert report.divergences[0].critical is True
        assert len(report.insights) == 1
        assert report.insights[0].category == "perf"

    def test_build_report_minimal(self):
        data = {"executive_summary": "", "consensus": [], "divergences": [], "insights": []}
        report = self.synth._build_report(data, SynthesisStatus.SUCCESS)
        assert report.status == SynthesisStatus.SUCCESS
        assert len(report.consensus) == 0

    def test_build_empty_report(self):
        report = self.synth._build_empty_report("No responses")
        assert report.status == SynthesisStatus.EMPTY
        assert "No responses" in report.executive_summary
        assert report.error == "No responses"

    def test_build_empty_report_no_judge_model(self):
        report = self.synth._build_empty_report("none")
        assert report.judge_model == ""


class TestNodeLabel:
    """Tests for _node_label static method."""

    def test_initial_round_label(self):
        assert "初始回答" in Synthesizer._node_label("round1_initial")

    def test_critique_label(self):
        assert "批判分析" in Synthesizer._node_label("round2_critique")

    def test_revise_label(self):
        assert "修订回答" in Synthesizer._node_label("round3_revise")

    def test_judge_label(self):
        assert "合成" in Synthesizer._node_label("judge_synthesis")

    def test_generic_label(self):
        label = Synthesizer._node_label("custom_node")
        assert "节点" in label
        assert "custom_node" in label


class TestTemplate:
    """Tests for template loading and rendering."""

    def test_default_template_exists(self):
        assert DEFAULT_SYNTHESIS_TEMPLATE
        assert "{{ prompt }}" in DEFAULT_SYNTHESIS_TEMPLATE
        assert "{{ answers }}" in DEFAULT_SYNTHESIS_TEMPLATE

    def test_retry_template_exists(self):
        assert RETRY_TEMPLATE
        assert "{{ prompt }}" in RETRY_TEMPLATE

    def test_render_template_with_jinja(self):
        synth = Synthesizer(judge_agent=None, template="Hello {{ name }}!")
        result = synth._render_template(synth._synth_jinja, synth._synthesis_template, name="World")
        assert result == "Hello World!"

    def test_render_template_fallback(self):
        result = Synthesizer._render_template(
            None,  # No jinja
            "Hello {{ name }}!",
            name="World",
        )
        assert result == "Hello World!"

    def test_load_custom_template_file_not_found(self):
        from conclave.synthesizer import _load_custom_template
        with pytest.raises(FileNotFoundError):
            _load_custom_template("/nonexistent/path/template.jinja2")

    def test_init_with_template_path(self, tmp_path):
        tmpl_file = tmp_path / "custom.jinja2"
        tmpl_file.write_text("Custom: {{ prompt }}")
        synth = Synthesizer(judge_agent=None, template_path=str(tmpl_file))
        assert "Custom: {{ prompt }}" in synth._synthesis_template


class TestSynthesizerProperties:
    """Tests for Synthesizer properties."""

    def test_judge_model_no_judge(self):
        synth = Synthesizer(judge_agent=None)
        assert synth.judge_model == ""

    def test_judge_model_with_agent(self):
        agent = MagicMock()
        agent.model = "gpt-5.6-sol"
        synth = Synthesizer(judge_agent=agent)
        assert synth.judge_model == "gpt-5.6-sol"


class TestBuildAnswersText:
    """Tests for _build_answers_text."""

    def test_empty_messages(self):
        synth = Synthesizer(judge_agent=None)
        result = synth._build_answers_text({})
        assert result == ""

    def test_with_error_messages(self):
        from conclave.message import Message, ErrorCode
        synth = Synthesizer(judge_agent=None)
        err_msg = Message.error_message(
            code=ErrorCode.TIMEOUT,
            message="Timed out",
            agent_id="fail-agent",
        )
        err_msg.model = "fail-model"
        result = synth._build_answers_text({"round1_initial": [err_msg]})
        assert "Error: Timed out" in result

    def test_build_answers_skips_non_message(self):
        synth = Synthesizer(judge_agent=None)
        result = synth._build_answers_text({"round1_initial": [42, "not a message"]})
        assert result == "" or "初始回答" in result
