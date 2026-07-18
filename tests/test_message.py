"""Test Message protocol V4: Message, ContentBlock, ErrorInfo, ErrorCode."""

import uuid
import pytest
from conclave.message import ContentBlock, ErrorCode, ErrorInfo, Message


class TestErrorInfo:
    """Tests for ErrorInfo dataclass."""

    def test_create_error_info(self):
        err = ErrorInfo(code=ErrorCode.TIMEOUT, message="Request timed out", retryable=True)
        assert err.code == ErrorCode.TIMEOUT
        assert err.message == "Request timed out"
        assert err.retryable is True

    def test_to_dict(self):
        err = ErrorInfo(code=ErrorCode.AUTH_ERROR, message="Invalid key")
        d = err.to_dict()
        assert d["code"] == "auth_error"
        assert d["message"] == "Invalid key"
        assert d["retryable"] is False

    def test_from_dict(self):
        data = {"code": "rate_limited", "message": "Too many requests", "retryable": True}
        err = ErrorInfo.from_dict(data)
        assert err.code == ErrorCode.RATE_LIMITED
        assert err.message == "Too many requests"
        assert err.retryable is True

    def test_roundtrip(self):
        original = ErrorInfo(code=ErrorCode.NODE_FAILURE, message="Node crashed", retryable=False)
        d = original.to_dict()
        restored = ErrorInfo.from_dict(d)
        assert restored.code == original.code
        assert restored.message == original.message


class TestContentBlock:
    """Tests for ContentBlock dataclass and factory methods."""

    def test_create_text_block(self):
        block = ContentBlock.text("Hello world")
        assert block.type == "text"
        assert block.data == "Hello world"
        assert block.mime_type == "text/plain"

    def test_create_image_block(self):
        block = ContentBlock.image("base64data", mime_type="image/jpeg")
        assert block.type == "image"
        assert block.data == "base64data"
        assert block.mime_type == "image/jpeg"

    def test_create_file_block(self):
        block = ContentBlock.file("content", filename="test.txt")
        assert block.type == "file"
        assert block.data == "content"
        assert block.mime_type == "application/octet-stream"

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="Invalid ContentBlock type"):
            ContentBlock(type="invalid", data="test")

    def test_to_dict(self):
        block = ContentBlock.text("hello")
        d = block.to_dict()
        assert d["type"] == "text"
        assert d["data"] == "hello"

    def test_to_dict_omits_empty_mime_type(self):
        block = ContentBlock(type="text", data="test")
        d = block.to_dict()
        assert "mime_type" not in d

    def test_to_dict_with_metadata(self):
        block = ContentBlock(type="text", data="test", metadata={"key": "value"})
        d = block.to_dict()
        assert d["metadata"] == {"key": "value"}

    def test_from_dict_minimal(self):
        data = {"type": "text", "data": "hello"}
        block = ContentBlock.from_dict(data)
        assert block.type == "text"
        assert block.data == "hello"
        assert block.mime_type == ""
        assert block.metadata == {}

    def test_roundtrip(self):
        original = ContentBlock.image("imgdata", mime_type="image/png")
        original.metadata = {"width": 100}
        restored = ContentBlock.from_dict(original.to_dict())
        assert restored.type == original.type
        assert restored.data == original.data
        assert restored.mime_type == original.mime_type
        assert restored.metadata == original.metadata


class TestErrorCode:
    """Tests for ErrorCode enum."""

    def test_all_error_codes_exist(self):
        codes = {e.value for e in ErrorCode}
        expected = {
            "unknown", "timeout", "rate_limited", "auth_error",
            "provider_unavailable", "model_not_found", "invalid_request",
            "content_filter", "context_length_exceeded",
            "version_mismatch", "invalid_message", "agent_not_found",
            "cycle_detected", "node_failure", "graph_timeout",
        }
        assert codes == expected

    def test_from_value(self):
        assert ErrorCode("timeout") == ErrorCode.TIMEOUT
        assert ErrorCode("node_failure") == ErrorCode.NODE_FAILURE


class TestMessage:
    """Tests for Message dataclass."""

    def test_text_message_factory(self):
        msg = Message.text_message(text="Hello", role="user")
        assert msg.role == "user"
        assert msg.text == "Hello"
        assert len(msg.content) == 1
        assert msg.content[0].type == "text"
        assert msg.error is None
        assert not msg.is_error

    def test_image_message_factory(self):
        msg = Message.image_message(data="base64img", mime_type="image/png")
        assert msg.content[0].type == "image"
        assert msg.content[0].data == "base64img"

    def test_error_message_factory(self):
        msg = Message.error_message(
            code=ErrorCode.TIMEOUT,
            message="Timed out",
            retryable=True,
            agent_id="test-agent",
        )
        assert msg.role == "agent"
        assert msg.is_error
        assert msg.error.code == ErrorCode.TIMEOUT
        assert msg.error.retryable is True
        assert msg.agent_id == "test-agent"
        assert msg.content == []

    def test_invalid_role_raises(self):
        with pytest.raises(ValueError, match="Invalid role"):
            Message(
                id=uuid.uuid4(),
                role="invalid_role",
                content=[ContentBlock.text("test")],
            )

    def test_valid_roles(self):
        for role in ("user", "agent", "system", "judge"):
            msg = Message(id=uuid.uuid4(), role=role)
            assert msg.role == role

    def test_to_dict(self):
        msg = Message.text_message(text="test", role="user", agent_id="agent-1", model="gpt-4")
        d = msg.to_dict()
        assert d["role"] == "user"
        assert d["agent_id"] == "agent-1"
        assert d["model"] == "gpt-4"
        assert len(d["content"]) == 1

    def test_to_dict_with_parent(self):
        parent_id = uuid.uuid4()
        msg = Message.text_message(text="child", role="agent", parent_id=parent_id)
        d = msg.to_dict()
        assert d["parent_id"] == str(parent_id)

    def test_to_dict_with_error(self):
        msg = Message.error_message(ErrorCode.UNKNOWN, "test error")
        d = msg.to_dict()
        assert d["error"]["code"] == "unknown"

    def test_from_dict(self):
        msg_id = uuid.uuid4()
        data = {
            "id": str(msg_id),
            "role": "agent",
            "content": [{"type": "text", "data": "hello"}],
            "agent_id": "test",
            "model": "gpt-4",
        }
        msg = Message.from_dict(data)
        assert msg.id == msg_id
        assert msg.role == "agent"
        assert msg.text == "hello"
        assert msg.agent_id == "test"

    def test_from_dict_with_error(self):
        msg_id = uuid.uuid4()
        data = {
            "id": str(msg_id),
            "role": "agent",
            "content": [],
            "error": {"code": "timeout", "message": "timeout", "retryable": True},
        }
        msg = Message.from_dict(data)
        assert msg.is_error
        assert msg.error.code == ErrorCode.TIMEOUT

    def test_roundtrip(self):
        original = Message.text_message(
            text="full roundtrip test",
            role="agent",
            agent_id="agent-1",
            model="model-1",
            parent_id=uuid.uuid4(),
        )
        restored = Message.from_dict(original.to_dict())
        assert restored.id == original.id
        assert restored.role == original.role
        assert restored.text == original.text
        assert restored.agent_id == original.agent_id
        assert restored.model == original.model

    def test_text_property_concatenates(self):
        msg = Message(
            id=uuid.uuid4(),
            role="agent",
            content=[
                ContentBlock.text("Hello "),
                ContentBlock.text("World"),
                ContentBlock.image("img"),
            ],
        )
        assert msg.text == "Hello World"

    def test_text_property_empty(self):
        msg = Message(id=uuid.uuid4(), role="agent")
        assert msg.text == ""

    def test_repr(self):
        msg = Message.text_message(text="short", role="agent", agent_id="a1", model="m1")
        r = repr(msg)
        assert "agent/a1(m1)" in r
        assert "short" in r

    def test_defaults(self):
        msg = Message(id=uuid.uuid4(), role="user")
        assert msg.content == []
        assert msg.parent_id is None
        assert msg.agent_id is None
        assert msg.model is None
        assert msg.metadata == {}
        assert msg.error is None
