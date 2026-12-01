"""Requires actual LangGraph. All provider calls are mocked."""
import unittest
from backend.agent import ReasoningAgent
from backend.groq_client import Usage, ProviderError, GroqClient
from backend.schemas import IndependentPlan
from tests.test_semantic_verifier import QUESTION, plan, solution
from backend.config import DEFAULT_QUESTION
from unittest.mock import patch, Mock
import json

class FakeClient:
    def __init__(self, answers, evidence=None):
        self.answers=iter(answers); self.evidence=evidence or plan(); self.formulations=[]; self.payloads=[]
    def generate(self,payload,usage):
        self.payloads.append(payload); usage.requests+=1
        item=next(self.answers)
        if isinstance(item,Exception): raise item
        return item
    def formulate(self,question,usage):
        self.formulations.append(question); usage.requests+=1
        if isinstance(self.evidence,Exception): raise self.evidence
        return self.evidence

class GraphTests(unittest.TestCase):
    def test_two_calls_and_progress(self):
        c=FakeClient([solution()]); updates=[]
        r=ReasoningAgent(c).solve(QUESTION,[],Usage(),progress=lambda label,n:updates.append(n))
        self.assertEqual((r.requests,r.retries,r.score),(2,0,100))
        self.assertEqual(c.formulations,[QUESTION]); self.assertEqual(updates[-1],100)
    def test_repair_reuses_evidence(self):
        c=FakeClient([solution('₹12,000'),solution()]); r=ReasoningAgent(c).solve(QUESTION,[],Usage())
        self.assertEqual((r.requests,r.retries,r.first_answer),(3,1,'₹12,000'))
        self.assertEqual(r.solution.final_answer,'₹12,985.60'); self.assertEqual(c.formulations,[QUESTION]); self.assertTrue(c.payloads[1]['feedback'])
    def test_fast_mode(self):
        c=FakeClient([solution()]); r=ReasoningAgent(c).solve(QUESTION,[],Usage(),verified=False)
        self.assertEqual((r.requests,r.score),(1,25)); self.assertEqual(c.formulations,[])
    def test_provider_error_degrades(self):
        c=FakeClient([solution()],ProviderError('Quota reached')); r=ReasoningAgent(c).solve(QUESTION,[],Usage())
        self.assertEqual(r.requests,2); self.assertEqual(r.checks[0].status,'unverified')
    def test_bound_repair(self):
        c=FakeClient([solution('₹12,000'),solution('₹13,000')]); r=ReasoningAgent(c).solve(QUESTION,[],Usage())
        self.assertEqual(r.requests,3); self.assertEqual(r.status,'Needs review')
    def test_repair_disabled(self):
        c=FakeClient([solution('₹12,000')]); r=ReasoningAgent(c).solve(QUESTION,[],Usage(),retry=False)
        self.assertEqual(r.requests,2); self.assertEqual(r.status,'Needs review')
    def test_blind_transport(self):
        response=Mock(status_code=200,headers={});response.json.return_value={'choices':[{'message':{'content':plan().model_dump_json()}}],'usage':{'total_tokens':50}}
        with patch('backend.groq_client.requests.post',return_value=response) as post:
            GroqClient('fake').formulate(QUESTION,Usage())
        data=json.loads(post.call_args.kwargs['json']['messages'][1]['content']);self.assertEqual(data,{'question':QUESTION})

if __name__=='__main__': unittest.main()
