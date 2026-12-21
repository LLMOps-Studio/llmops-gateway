from evenbeam_gateway.formats import OllamaFormat


class TestOptionsToOpenAI:
    def test_json_format_asks_for_a_json_object(self):
        mapped = OllamaFormat.options_to_openai({"format": "json"})

        assert mapped["response_format"] == {"type": "json_object"}

    def test_schema_format_asks_for_that_schema(self):
        schema = {"type": "object", "properties": {"order_id": {"type": "string"}}}

        mapped = OllamaFormat.options_to_openai({"format": schema})

        assert mapped["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema},
        }

    def test_no_format_sends_no_response_format(self):
        mapped = OllamaFormat.options_to_openai({"options": {"temperature": 0}})

        assert mapped == {"temperature": 0}
