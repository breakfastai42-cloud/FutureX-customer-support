import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from admin_panel.api import create_app
from config.settings import Settings


class EmptyDatabase:
    async def list_escalations(self):
        return []

    async def list_feedback(self):
        return []

    async def list_paused_chats(self):
        return []


class EmptyRAG:
    async def list_knowledge(self):
        return []


class AdminPanelTests(unittest.TestCase):
    def test_dashboard_and_api_require_basic_auth(self) -> None:
        settings = Settings(
            _env_file=None,
            admin_username="staff",
            admin_password="0123456789abcdef",
            database_path=Path("data/test.sqlite3"),
        )
        app = create_app(settings, EmptyDatabase(), EmptyRAG(), object(), object())

        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 401)
            self.assertEqual(client.get("/api/chats/paused").status_code, 401)
            health = client.get("/healthz")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json(), {"status": "ok"})
            self.assertEqual(health.headers["cache-control"], "no-store")
            health_head = client.head("/healthz")
            self.assertEqual(health_head.status_code, 200)
            self.assertEqual(health_head.content, b"")
            self.assertEqual(health_head.headers["cache-control"], "no-store")
            status = client.get("/status")
            self.assertEqual(status.status_code, 200)
            self.assertIn("Support is running", status.text)
            self.assertEqual(status.headers["cache-control"], "no-store")
            self.assertNotIn("Chat ID", status.text)
            status_head = client.head("/status")
            self.assertEqual(status_head.status_code, 200)
            self.assertEqual(status_head.content, b"")
            self.assertEqual(status_head.headers["cache-control"], "no-store")
            authenticated = client.get("/", auth=("staff", "0123456789abcdef"))
            self.assertEqual(authenticated.status_code, 200)
            self.assertIn("Customer Service", authenticated.text)
            self.assertEqual(client.get("/openapi.json").status_code, 404)


if __name__ == "__main__":
    unittest.main()
