"""The search half of RAG: find the two API operations that a plain-language request talks about."""
from qdrant_client import QdrantClient, models

from app.catalog import Operation


class ApiSearch:
    def __init__(self, operations: dict[str, Operation], embedder, client: QdrantClient | None = None):
        self.operations, self.embedder = operations, embedder
        self.client = client or QdrantClient(":memory:")   # pass QdrantClient(url=...) to use a server
        items = list(operations.values())
        vectors = embedder.documents([f"{o.system}. {o.summary}. {o.description} {o.schema.get('description', '')}" for o in items])
        if self.client.collection_exists("operations"):
            self.client.delete_collection("operations")
        self.client.create_collection("operations", vectors_config=models.VectorParams(size=len(vectors[0]),
                                                                                       distance=models.Distance.COSINE))
        self.client.upsert("operations", [models.PointStruct(id=i, vector=v, payload={"operation": o.id, "role": o.role})
                                          for i, (o, v) in enumerate(zip(items, vectors))])

    def find(self, request: str, role: str, limit: int = 3) -> list[tuple[str, float]]:
        only = models.Filter(must=[models.FieldCondition(key="role", match=models.MatchValue(value=role))])
        points = self.client.query_points("operations", query=self.embedder.query(request), query_filter=only, limit=limit).points
        return [(p.payload["operation"], p.score) for p in points]

    def find_pair(self, request: str, matcher) -> tuple[list[str], list[str]]:
        """Rank sources and targets together: a good pair fits the request, and its fields fit each other."""
        sources, targets = self.find(request, "source"), self.find(request, "target")
        ranked = []
        for s, s_score in sources:
            for t, t_score in targets:
                found = matcher.match(self.operations[s], self.operations[t])
                needed = [f.path for f in self.operations[t].fields if f.required]
                covered = sum(found[path][0] is not None for path in needed) / (len(needed) or 1)
                ranked.append((s_score + t_score + covered, s, t))
        ranked.sort(reverse=True)
        return list(dict.fromkeys(s for _, s, _ in ranked)), list(dict.fromkeys(t for _, _, t in ranked))
