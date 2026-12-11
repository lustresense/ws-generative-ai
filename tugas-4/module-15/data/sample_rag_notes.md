# Phase 4 RAG Notes

## Overview
Retrieval-Augmented Generation (RAG) grounds language model responses in external documents fetched at query time. Instead of relying solely on parametric weights, a RAG system retrieves relevant chunks and inserts them into the prompt context.

## Chunking Guidelines
- Technical documentation works well with recursive character splitting between 350 and 600 characters and 10-15% overlap.
- Prose articles benefit from sentence-aware chunking that preserves complete thoughts.
- Short FAQ items can use fixed-size character chunks with minimal overlap.

## Metadata Filtering
Attaching `source`, `page`, `category`, and `difficulty` metadata to every chunk allows pre-filtering before vector similarity ranking.
