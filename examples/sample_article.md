# Acme Corp: Building an AI Memory Engine

Acme Corp is an artificial intelligence company founded in 2024 and headquartered in
Berlin, Germany. The company builds infrastructure for long-term memory and context
management for AI agents.

## Funding

In February 2024, Acme Corp raised a 7.5 million USD seed round led by Pebblebed, with
participation from several angel investors. The round was used to grow the engineering
team and accelerate development of the core memory engine.

## Founders

The company was founded by Vasilije, who previously worked on search infrastructure at a
large technology company, and by Keith, an expert in distributed systems. The two met
while collaborating on an open-source project.

## Product

Acme's core product is a data engine that ingests documents, extracts an event and entity
graph using large language models, and retrieves over that graph. It runs locally with an
embedded database by default, and scales to production databases such as PostgreSQL,
MySQL, OceanBase, and Elasticsearch when needed.

The engine exposes a small API: ingest a document, extract the graph, and search across
several retrieval strategies including vector, atomic, and multi-hop.
