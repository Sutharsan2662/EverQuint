import json
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from backend.main import app
from backend.schemas import Solution, Visualization

class GeneralSolverTests(unittest.TestCase):
    def test_unseen_question_is_forwarded_and_render_data_returned(self):
        question = "Find the next term: 3, 7, 15, 31."
        data = dict(category="Number series", plan=["Identify pattern"], formulas=["2n+1"], steps=["Double and add one.", "31*2+1=63"], calculations=[{"expression":"31*2+1","result":"63"}], final_answer="63", assumptions=["Assuming the observed recurrence continues."], visualization={"kind":"sequence","title":"Pattern","items":[{"label":str(x),"detail":""} for x in [3,7,15,31,63]]})
        def generate(self, payload, usage):
            self_outer.assertEqual(payload["question"], question)
            usage.requests += 1
            return Solution.model_validate(data)
        self_outer = self
        with patch("backend.groq_client.GroqClient.generate", generate):
            response = TestClient(app).post("/api/solve", json={"question": question, "verified": False})
        events = [json.loads(line) for line in response.text.splitlines()]
        result = next(e["result"] for e in events if e["type"] == "result")
        self.assertEqual(result["solution"]["final_answer"], "63")
        self.assertEqual(result["solution"]["visualization"]["kind"], "sequence")
        self.assertEqual(result["checks"][0]["status"], "unverified")
        self.assertEqual(result["score"], 25)
        self.assertEqual(result["requests"], 1)

    def test_multiple_unseen_categories_via_mocked_transport(self):
        from unittest.mock import Mock
        from backend.groq_client import GroqClient
        from backend.agent import ReasoningAgent
        from backend.groq_client import Usage
        cases = [
            ("A bag contains 3 red and 7 blue balls. What is the probability of drawing a red ball?", "Probability", "3/10", "3/10", "3/10"),
            ("Divide 180 in the ratio 2:3.", "Ratios", "72 and 108", "180*2/5", "72"),
            ("All tulips are flowers. All flowers are plants. Are all tulips plants?", "Logical reasoning", "Yes", None, None),
        ]
        for question, category, answer, expression, result in cases:
            with self.subTest(category=category):
                data = dict(category=category, plan=["Apply the relevant method"], formulas=[], steps=["Worked example for transport testing"], calculations=[{"expression":expression,"result":result}] if expression else [], final_answer=answer, assumptions=[], visualization=None)
                response = Mock(status_code=200, headers={})
                response.json.return_value = {"choices":[{"message":{"content":json.dumps(data)}}], "usage":{"total_tokens":100}}
                with patch("backend.groq_client.requests.post", return_value=response) as request:
                    output = ReasoningAgent(GroqClient("mock-key")).solve(question, [], Usage(), verified=False)
                sent = json.loads(request.call_args.kwargs["json"]["messages"][1]["content"])
                self.assertEqual(sent["question"], question)
                self.assertEqual(output.solution.final_answer, answer)
                self.assertEqual(output.requests, 1)
                self.assertEqual(output.checks[0].status, "unverified")

    def test_visualization_schema(self):
        for invalid in [-1, None, float("inf")]:
            with self.assertRaises(ValidationError):
                Visualization.model_validate({"kind":"bars","title":"Bars","items":[{"label":"A","value":invalid}]})
        with self.assertRaises(ValidationError):
            Visualization.model_validate({"kind":"html","title":"Unsafe","items":[{"label":"A"}]})

if __name__ == "__main__": unittest.main()
