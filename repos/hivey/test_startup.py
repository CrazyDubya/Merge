"""
Startup and end-to-end tests for the service, using a fake LLM.

Run with: python -m unittest test_startup
"""

import json
import os
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ["SWARM_API_KEY"] = "test-key"
os.environ.setdefault("OPENAI_API_KEY", "dummy")

# The service opens its database and log file in the current directory.
_START_DIR = os.getcwd()
_IMPORT_DIR = tempfile.TemporaryDirectory()
os.chdir(_IMPORT_DIR.name)

from fastapi.testclient import TestClient  # noqa: E402

import swarm_service  # noqa: E402
import swarms  # noqa: E402

HEADERS = {"X-API-Key": "test-key"}


def tearDownModule():
    os.chdir(_START_DIR)
    _IMPORT_DIR.cleanup()


def fake_llm(model_name, messages, **kwargs):
    if "decompose" in messages[-1]["content"]:
        step = {"agent": "GeographyAgent", "subtask": "Draw a map"}
        content = json.dumps({"subtasks": [step]})
    else:
        content = f"Done: {messages[-1]['content']}"
    message = {"content": content}
    # xAI replies use "choices", Ollama replies use "message"
    return {"choices": [{"message": message}], "message": message}


class StartupTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        for patcher in (
            patch.object(swarm_service, "EXPECTED_API_KEY", "test-key"),
            patch.object(swarm_service, "SUPERVISOR_INTERVAL_SECONDS", 0.05),
            patch.object(swarms, "call_xai_chat", fake_llm),
            patch.object(swarms, "call_ollama_chat", fake_llm),
            patch.object(swarms, "get_embedding", lambda text: [1.0, 0.0]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def finish_task(self, client, description):
        reply = client.post(
            "/tasks", headers=HEADERS, json={"task_description": description}
        )
        self.assertLess(reply.status_code, 300, reply.text)
        url = f"/tasks/{reply.json()['task_id']}"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            reply = client.get(url, headers=HEADERS)
            self.assertEqual(reply.status_code, 200, reply.text)
            if reply.json()["status"] in ("completed", "failed"):
                return reply.json()
            time.sleep(0.05)
        self.fail(f"Task did not finish: {reply.json()}")

    def test_new_database(self):
        with TestClient(swarm_service.app) as client:
            self.assertEqual(client.get("/hello").status_code, 200)
            row = swarm_service.main_db_connection.execute(
                "SELECT agent_type, llm_model_identifier, task_count"
                " FROM agents WHERE name = 'GeographyAgent'"
            ).fetchone()
        self.assertEqual(row, ("worker", "ollama/long-gemma", 0))

    def test_database_from_before_the_fix(self):
        conn = sqlite3.connect(swarms.DB_NAME)
        conn.execute(
            "CREATE TABLE agents (name TEXT PRIMARY KEY, instructions TEXT,"
            " agent_type TEXT, llm_model_identifier TEXT, functions_json TEXT)"
        )
        conn.execute("INSERT INTO agents (name) VALUES ('CustomAgent')")
        conn.commit()
        conn.close()
        for _ in range(2):  # the second start must not migrate again
            with TestClient(swarm_service.app):
                names = swarm_service.main_db_connection.execute(
                    "SELECT name FROM agents"
                ).fetchall()
            self.assertIn(("CustomAgent",), names)

    def test_task_runs_to_completion(self):
        with TestClient(swarm_service.app) as client:
            task = self.finish_task(client, "Build a world")
        self.assertEqual(task["status"], "completed", task)
        self.assertIn("Done: ", json.dumps(task["result"]))

    def test_agent_run_saves_experience_and_stats(self):
        with TestClient(swarm_service.app):
            swarm = swarm_service.swarm_instance
            swarm.run_agent("GeographyAgent", "Draw a map")
            swarm.knowledge_base.add_memory("GeographyAgent", "note", "hills")
            db = swarm_service.main_db_connection
            count = "SELECT COUNT(*) FROM "
            self.assertGreater(db.execute(count + "experiences").fetchone()[0], 0)
            self.assertEqual(db.execute(count + "memories").fetchone(), (1,))
            stats = db.execute(
                "SELECT task_count, last_active IS NOT NULL FROM agents"
                " WHERE name = 'GeographyAgent'"
            ).fetchone()
        self.assertEqual(stats, (1, 1))


if __name__ == "__main__":
    unittest.main()
