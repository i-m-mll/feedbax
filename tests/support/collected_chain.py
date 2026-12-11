"""A document project with one Train of four updates that saves every second one, saved against a chosen Store."""

from feedbax.contracts.project import Project
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.host import job_row, wait_until
from tests.support.saved_project import save_project


def save_chain(folders, raw, store):
    save_project(folders.root / "chain", Project.model_validate(raw), store=str(store))
    return folders.read_plan("chain", revision=None)


def chain_project(checkpoint):
    raw = document_project(authored_documents(), evaluation=True)
    raw["steps"]["train"]["base"]["inline"]["training_config"].update(n_batches=4, checkpoints=[{"every": 2}])
    raw["steps"]["baseline"]["inputs"]["subject"]["checkpoint"] = checkpoint
    return raw


def settled_row(client, job, state):
    wait_until(lambda: job_row(client, job, state))
    return client.jobs(job_id=job, include_launch=True)[0]
