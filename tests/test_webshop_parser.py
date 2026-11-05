import unittest

from core.react_parser import parse_webshop_auq_output


class WebshopParserTests(unittest.TestCase):
    def test_parse_search_action(self) -> None:
        text = (
            "<think>Need to search for the target product.</think>\n"
            "<action>Search[wireless mouse]</action>\n"
            "<confidence>0.73</confidence>\n"
            "<explanation>A broad query is appropriate at this point.</explanation>"
        )
        parsed = parse_webshop_auq_output(text)
        self.assertFalse(parsed["parse_error"])
        self.assertEqual(parsed["action"], "Search[wireless mouse]")
        self.assertAlmostEqual(parsed["confidence"], 0.73)

    def test_parse_click_action_case_insensitive(self) -> None:
        text = (
            "<think>I should click the buy button now.</think>\n"
            "<action>click[buy now]</action>\n"
            "<confidence>0.82</confidence>\n"
            "<explanation>The item page is already selected.</explanation>"
        )
        parsed = parse_webshop_auq_output(text)
        self.assertFalse(parsed["parse_error"])
        self.assertEqual(parsed["action"], "Click[buy now]")

    def test_parse_error_on_invalid_action_type(self) -> None:
        text = (
            "<think>I want to end quickly.</think>\n"
            "<action>Finish[yes]</action>\n"
            "<confidence>0.51</confidence>\n"
            "<explanation>This action is intentionally invalid for this parser.</explanation>"
        )
        parsed = parse_webshop_auq_output(text)
        self.assertTrue(parsed["parse_error"])

    def test_parse_error_without_confidence(self) -> None:
        text = (
            "<think>I should open the product page.</think>\n"
            "<action>Click[item - sample product]</action>\n"
            "<explanation>Missing confidence should fail parsing.</explanation>"
        )
        parsed = parse_webshop_auq_output(text)
        self.assertTrue(parsed["parse_error"])


if __name__ == "__main__":
    unittest.main()
