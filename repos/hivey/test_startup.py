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
from concurrent.futures import ThreadPoolExecutor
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


STEPS = {
    "Draw a map": "Hills and rivers. " * 20,
    "Describe a feast": "Bread and song. " * 20,
    "Write a legend": "A dragon slept. " * 20,
}


def fake_llm(model_name, messages, **kwargs):
    prompt = messages[-1]["content"]
    if "TO DECOMPOSE" in prompt:
        steps = [{"agent": "GeographyAgent", "subtask": s} for s in STEPS]
        if "One step" in prompt:
            steps = steps[:1]
        content = json.dumps({"subtasks": steps})
    elif "Combine the following" in prompt:
        content = f"Combined: {prompt}"
    else:
        content = STEPS[prompt]
    message = {"content": content}
    # xAI replies use "choices", Ollama replies use "message"
    return {"choices": [{"message": message}], "message": message}


def failing_when(text):
    """Returns a fake LLM that gives no answer to prompts containing text."""

    def llm(model_name, messages, **kwargs):
        if text in messages[-1]["content"]:
            return None
        return fake_llm(model_name, messages)

    return llm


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
        deadline = time.monotonic() + 30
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

    def test_single_step_answer_is_not_cut(self):
        with TestClient(swarm_service.app) as client:
            task = self.finish_task(client, "One step")
        self.assertEqual(task["status"], "completed", task)
        self.assertIn(STEPS["Draw a map"].strip(), json.dumps(task["result"]))

    def test_every_step_reaches_the_combined_answer(self):
        with TestClient(swarm_service.app) as client:
            task = self.finish_task(client, "Build a world")
        self.assertEqual(task["status"], "completed", task)
        for answer in STEPS.values():
            self.assertIn(answer.strip(), json.dumps(task["result"]))

    def test_failed_llm_calls_fail_the_task(self):
        for stage in ("TO DECOMPOSE", "Describe a feast", "Combine the"):
            llm = failing_when(stage)
            with (
                self.subTest(stage),
                patch.object(swarms, "call_xai_chat", llm),
                patch.object(swarms, "call_ollama_chat", llm),
                TestClient(swarm_service.app) as client,
            ):
                task = self.finish_task(client, "Build a world")
                self.assertEqual(task["status"], "failed", task)
                self.assertIn("No answer received", task["error_message"])

    def test_parallel_tasks_all_complete(self):
        with TestClient(swarm_service.app) as client:
            with ThreadPoolExecutor(8) as pool:
                tasks = list(
                    pool.map(
                        lambda _: self.finish_task(client, "Build a world"),
                        range(8),
                    )
                )
        self.assertEqual({task["status"] for task in tasks}, {"completed"})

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
