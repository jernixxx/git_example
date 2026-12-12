import json
import unittest
from unittest.mock import patch

import httpx

from app import app


class ProxyTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        env = {"MODEL": "demo", "API_KEY": "test-key", "BASE_URL": "https://llm.test/v1/"}
        self.enterContext(patch.dict("os.environ", env))
        upstream = httpx.AsyncClient(
            base_url=env["BASE_URL"], transport=httpx.MockTransport(self.handle),
        )
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ))
        await self.enterAsyncContext(upstream)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.enterContext(patch.object(app.state.client, "send", upstream.send))
        self.requests = []
        self.reply = httpx.Response(200, json={"choices": [{"message": {"content": "Из-за хлорофилла."}}]})

    def handle(self, request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    async def test_contract(self):
        query = "почему трава зелёная"
        result = await self.client.post("/ask", json={"query": query})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {"answer": "Из-за хлорофилла."})
        req, = self.requests
        self.assertEqual(req.method, "POST")
        self.assertEqual(str(req.url), "https://llm.test/v1/chat/completions")
        self.assertEqual(req.headers["Authorization"], "Bearer test-key")
        self.assertEqual(json.loads(req.content), {
            "model": "demo", "messages": [{"role": "user", "content": query}], "stream": False,
        })

    async def test_validation(self):
        for data in ({}, {"query": "   "}, {"query": 123}, {"query": None}):
            result = await self.client.post("/ask", json=data)
            self.assertEqual(result.status_code, 422)
        self.assertEqual(self.requests, [])

    async def test_provider_error(self):
        self.reply = httpx.Response(401, text="test-key")
        result = await self.client.post("/ask", json={"query": "test"})
        self.assertEqual(result.status_code, 502)
        self.assertNotIn("test-key", result.text)

    async def test_invalid_completion(self):
        self.reply = httpx.Response(200, json={"choices": []})
        result = await self.client.post("/ask", json={"query": "test"})
        self.assertEqual(result.status_code, 502)

    async def test_timeout(self):
        self.reply = httpx.ReadTimeout("timeout")
        result = await self.client.post("/ask", json={"query": "test"})
        self.assertEqual(result.status_code, 504)


if __name__ == "__main__":
    unittest.main()
