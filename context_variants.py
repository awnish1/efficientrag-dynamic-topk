"""Explicit NEW context variant; not asserted to be the lost historical selector."""
VARIANT_NAME = 'nonterminate_first_occurrence_id_dedup_max10_v1'
VARIANT_STATUS = 'new_variant_historical_equivalence_not_assumed'


def recovered_nonterminate(sample):
    """Same round/filter/order semantics as recovered selected_documents()."""
    documents=[]
    for round_number in range(4):
        round_data=sample.get(str(round_number))
        if round_data is None:
            break
        for document in round_data.get('docs',[]):
            if document.get('label') != '<TERMINATE>':
                documents.append(document)
    return documents


def first_occurrence_max10(sample):
    """Filter first, then deduplicate by exact corpus passage ID, then cap at 10.

    Composite // IDs remain one corpus passage. Different IDs with equal text
    are NOT collapsed; this reproducible ID-based choice is explicit.
    """
    selected=[];seen=set()
    for document in recovered_nonterminate(sample):
        document_id=document['id']
        if document_id in seen:
            continue
        seen.add(document_id);selected.append(document)
        if len(selected)==10:
            break
    return selected
