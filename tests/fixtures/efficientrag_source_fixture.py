"""Synthetic source fixture for exercising guarded integration without upstream code."""

import argparse

MAX_ITER = 4
CONTINUE_TAG = "<CONTINUE>"
TERMINATE_TAG = "<TERMINATE>"
FINISH_TAG = "<FINISH>"


def build_labeler_input(query, chunks, tokenizer, nlp):
    return query, chunks


def build_filter_input(query_info, tokenizer, nlp=None):
    return query_info


def label_info(labeler, tokenizer, nlp, query, chunks):
    infos = [""] * len(chunks)
    labels = [CONTINUE_TAG] * len(chunks)
    return infos, labels


def filter_query(filter, tokenizer, nlp, previous_query, info_list):
    return " ".join(info_list), previous_query


def parse_args():
    parser = argparse.ArgumentParser()
    return parser.parse_args()


def efficient_rag(
    labeler,
    filter,
    retriever,
    tokenizer,
    dataset,
    top_k: int = 10,
):
    nlp = spacy.load("en_core_web_sm")
    for sample in tqdm_rich(dataset):
        iter = 0
        filter_input = ""
        query = sample["question"]
        sample_chunks = {
            "query": query,
            "answer": sample["answer"],
            "oracle": [
                f"{sample['id']}-{chunk['positive_paragraph_idx']:02d}"
                for chunk in sample["decomposed_questions"].values()
            ],
            "oracle_docs": [
                chunk["positive_paragraph"]
                for chunk in sample["decomposed_questions"].values()
            ],
        }
        while iter < MAX_ITER:
            chunks = retriever.search(query, top_k=top_k)[0]
            chunk_texts = [chunk["text"] for chunk in chunks]
            infos, labels = label_info(labeler, tokenizer, nlp, query, chunk_texts)
            sample_chunks[iter] = {
                "query": query,
                "filter_input": filter_input,
                "docs": [],
            }
            next_query_info = []
            for info, label, chunk in zip(infos, labels, chunks):
                sample_chunks[iter]["docs"].append(
                    {
                        "id": chunk["id"],
                        "title": chunk["title"],
                        "text": chunk["text"],
                        "label": label,
                        "info": info,
                    }
                )
                if label == CONTINUE_TAG:
                    next_query_info.append(info)
                elif label in (TERMINATE_TAG, FINISH_TAG):
                    continue
            if len(next_query_info) == 0:
                break
            filter_input, query = filter_query(
                filter, tokenizer, nlp, query, next_query_info
            )
            iter += 1
        yield sample_chunks


def main(opt):
    result = efficient_rag(
        labeler, filter, retriever, tokenizer, dataset, top_k=opt.topk
    )
    with open(output_path, "w+", encoding="utf-8"):
        return result
