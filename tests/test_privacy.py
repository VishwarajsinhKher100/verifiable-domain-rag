import unittest

from verifiable_domain_rag.privacy import sanitize_chunk_for_llm


class SensitiveContextTests(unittest.TestCase):
    def test_employee_rows_and_direct_identifiers_are_redacted(self) -> None:
        original_text = (
            "employee_id | full_name | email | date_of_birth | salary\n"
            "FINEMP1000 | Alex Example | alex@example.test | 1990-01-02 | 120000\n"
            "Policy contact: support@example.test"
        )
        chunk = {"chunk_id": "employee_table", "text": original_text}

        sanitized, redaction_count = sanitize_chunk_for_llm(chunk)

        self.assertIn("employee_id | full_name", sanitized["text"])
        self.assertNotIn("Alex Example", sanitized["text"])
        self.assertNotIn("1990-01-02", sanitized["text"])
        self.assertNotIn("alex@example.test", sanitized["text"])
        self.assertNotIn("support@example.test", sanitized["text"])
        self.assertEqual(redaction_count, 2)
        self.assertEqual(chunk["text"], original_text)


if __name__ == "__main__":
    unittest.main()
