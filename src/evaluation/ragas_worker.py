"""Isolated Ragas adapter. The parent supplies only reviewed synthetic samples."""

import asyncio
from http.client import HTTPConnection
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import sys
import tomllib

JUDGE = "hermes3:8b"


def restrict_network(allow_judge):
    def guard(event, args):
        if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
            target = args if event == "socket.getaddrinfo" else args[1]
            if not allow_judge or target[:2] != ("127.0.0.1", 11434):
                raise PermissionError(
                    "Ragas evaluation permits only the requested local judge"
                )

    sys.addaudithook(guard)


def local_judge():
    from ragas.llms.base import InstructorBaseRagasLLM

    class OllamaJudge(InstructorBaseRagasLLM):
        """Use the output schema requested by Ragas and validate the verdict count."""

        def generate(self, prompt, response_model):
            body = dict(
                model=JUDGE,
                stream=False,
                format=response_model.model_json_schema(),
                messages=[dict(role="user", content=prompt)],
                options=dict(temperature=0, num_ctx=4096, num_predict=512),
            )
            client = HTTPConnection("127.0.0.1", 11434, timeout=150)
            try:
                client.request(
                    "POST",
                    "/api/chat",
                    json.dumps(body),
                    {"Content-Type": "application/json"},
                )
                reply = client.getresponse()
                if reply.status != 200:
                    raise RuntimeError("Local Ollama judge unavailable")
                data = json.loads(reply.read(1 << 20))
            finally:
                client.close()
            if not data.get("done") or data.get("done_reason") != "stop":
                raise ValueError("Incomplete judge response")
            result = response_model.model_validate_json(
                data["message"]["content"], strict=True
            )
            if response_model.__name__ == "StatementGeneratorOutput":
                self.statements = result.statements
            else:
                if len(result.statements) != len(self.statements) or any(
                    s.verdict not in {0, 1} for s in result.statements
                ):
                    raise ValueError("Invalid verdict count or value")
            return result

        async def agenerate(self, prompt, response_model):
            return await asyncio.to_thread(self.generate, prompt, response_model)

    return OllamaJudge()


def aggregate(values):
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("Invalid metric score")
    return dict(mean=statistics.fmean(values) if values else None, count=len(values))


async def evaluate(data):
    restrict_network(bool(data["answers"]))
    from ragas import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
    from ragas.metrics.collections import Faithfulness

    precision, recall = IDBasedContextPrecision(), IDBasedContextRecall()
    scores = dict(version=version("ragas"))
    for key in ("raw", "returned", "used"):
        p, r = [], []
        for row in data["rankings"]:
            sample = SingleTurnSample(
                retrieved_context_ids=row[key], reference_context_ids=row["reference"]
            )
            if row[key]:
                p.append(await precision.single_turn_ascore(sample))
            r.append(await recall.single_turn_ascore(sample))
        scores[key] = dict(precision=aggregate(p), recall=aggregate(r))
    if data["answers"]:
        metric = Faithfulness(llm=local_judge())
        values = []
        for item in data["answers"]:
            result = await metric.ascore(**item)
            if not math.isnan(result.value):
                values.append(result.value)
        scores["faithfulness"] = dict(
            **aggregate(values), eligible=len(data["answers"]), judge=JUDGE
        )
    return scores


def main():
    data = json.load(sys.stdin)
    config = Path(__file__).resolve().parents[2] / "pyproject.toml"
    groups = tomllib.loads(config.read_text(encoding="utf8"))["dependency-groups"]
    if groups["ragas"] != ["ragas==" + version("ragas")]:
        raise RuntimeError("Install the pinned Ragas group")
    print(json.dumps(asyncio.run(evaluate(data)), allow_nan=False))


if __name__ == "__main__":
    main()
