import logging

logger = logging.getLogger(__name__)


class ReciprocalRankFusion:

    def fuse(self, semantic_hits, bm25_hits):

        scores = {}

        k = 60

        for rank, hit in enumerate(semantic_hits):

            cid = hit["chunk_id"]

            if cid not in scores:
                scores[cid] = hit.copy()
                scores[cid]["rrf_score"] = 0

            scores[cid]["rrf_score"] += 1 / (k + rank + 1)

        for rank, hit in enumerate(bm25_hits):

            cid = hit["chunk_id"]

            if cid not in scores:
                scores[cid] = hit.copy()
                scores[cid]["rrf_score"] = 0

            scores[cid]["rrf_score"] += 1 / (k + rank + 1)

        fused = sorted(
            scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True,
        )

        logger.info(
            "RRF fused %d chunks.",
            len(fused),
        )

        return fused
