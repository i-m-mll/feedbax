"""Builders shared by the tests of saved update series."""

from tests.support.document_train_pair import authored_documents, document_project


def definition(rule):
    raw = document_project(authored_documents(), evaluation=True)
    raw["steps"]["train"]["base"]["inline"]["training_config"].update(n_batches=4, checkpoints=[{"every": 2}])
    raw["steps"]["baseline"]["inputs"]["subject"]["checkpoint"] = rule
    return raw
