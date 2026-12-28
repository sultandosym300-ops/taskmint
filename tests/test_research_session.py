from fastapi.testclient import TestClient
import pytest

from backend.main import create_app
from backend.store import Store
from research.session import SessionRepository, InvalidTransition


def test_session_create_and_compare_and_set_transitions_are_audited(tmp_path):
    store = Store(tmp_path / 'phase5.sqlite', owner='owner-a')
    store.setup()
    with store.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES ('owner-a','a@example.test','x','now')")
    repo = SessionRepository(store)
    created = repo.create('Compare two predeclared learning-rate families', {}, {'max_experiments': 3, 'max_trials': 12, 'cpu_seconds': 60, 'wall_seconds': 60, 'memory_bytes': 100_000_000, 'max_concurrent_jobs': 1})
    assert created['state'] == 'CREATED'
    planned = repo.transition(created['id'], 'CREATED', 'PLANNING', {'reason': 'goal recorded'}, event_id='plan-1')
    assert planned['state'] == 'PLANNING'
    replay = repo.transition(created['id'], 'CREATED', 'PLANNING', {'reason': 'goal recorded'}, event_id='plan-1')
    assert replay['state'] == 'PLANNING'
    assert len(repo.events(created['id'])) == 2
    with pytest.raises(InvalidTransition):
        repo.transition(created['id'], 'PLANNING', 'COMPLETED', {'reason': 'illegal'})


def test_sessions_are_owner_scoped_and_event_log_is_immutable(tmp_path):
    store = Store(tmp_path / 'phase5.sqlite', owner='owner-a')
    store.setup()
    with store.conn() as db:
        db.executemany("INSERT INTO users(id,email,password,created) VALUES (?,?,?,?)", [('owner-a','a@example.test','x','now'),('owner-b','b@example.test','x','now')])
    repo = SessionRepository(store)
    row = repo.create('A bounded research goal', {}, {'max_experiments': 2, 'max_trials': 4, 'cpu_seconds': 20, 'wall_seconds': 20, 'memory_bytes': 100_000_000, 'max_concurrent_jobs': 1})
    other = SessionRepository(store.scoped('owner-b'))
    with pytest.raises(KeyError):
        other.get(row['id'])
    with store.conn() as db, pytest.raises(Exception):
        db.execute("UPDATE research_session_events SET payload='{}' WHERE session=?", (row['id'],))


def test_cancellation_keeps_worker_reservation_until_acknowledged(tmp_path):
    store = Store(tmp_path / 'phase5-cancel.sqlite', owner='owner-a')
    store.setup()
    with store.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES ('owner-a','a@example.test','x','now')")
    repo = SessionRepository(store)
    row = repo.create('Cancellation race validation')
    with store.conn() as db:
        db.execute("UPDATE research_sessions SET state='RUNNING' WHERE id=?", (row['id'],))
        db.execute("INSERT INTO research_experiments VALUES ('exp',?,'owner-a',NULL,'k','{}','hash','RUNNING','now')", (row['id'],))
        db.execute("INSERT INTO research_replicates(id,experiment,replicate_key,seed,state) VALUES ('rep','exp','rk',1,'RUNNING')")
        db.execute("INSERT INTO research_attempts(id,replicate,attempt_no,state,worker,fencing,lease_expires,created) VALUES ('attempt','rep',1,'LEASED','w',1,9999999999,'now')")
    with pytest.raises(InvalidTransition):
        repo.transition(row['id'], 'RUNNING', 'CANCELLED', {'reason': 'cancel'})
    repo.transition(row['id'], 'RUNNING', 'CANCELLING', {'reason': 'cancel'}, event_id='cancel-request')
    with store.conn() as db:
        assert db.execute("SELECT cancel_requested FROM research_attempts WHERE id='attempt'").fetchone()[0] == 1
    with pytest.raises(InvalidTransition):
        repo.transition(row['id'], 'CANCELLING', 'CANCELLED', {'reason': 'not yet terminated'})
    with store.conn() as db:
        db.execute("UPDATE research_attempts SET state='CANCELLED',worker=NULL,lease_expires=NULL WHERE id='attempt'")
    assert repo.transition(row['id'], 'CANCELLING', 'CANCELLED', {'termination_verified': True})['state'] == 'CANCELLED'


def test_session_dispatch_fails_closed_without_sealed_evaluator_capability(tmp_path):
    store = Store(tmp_path / 'phase5-dispatch-gate.sqlite', owner='owner-a')
    store.setup()
    with store.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES ('owner-a','a@example.test','x','now')")
    repo = SessionRepository(store)
    row = repo.create('Blocked until holdout isolation is certified')
    repo.transition(row['id'], 'CREATED', 'PLANNING', {})
    repo.transition(row['id'], 'PLANNING', 'READY', {})
    with pytest.raises(InvalidTransition, match='sealed holdout evaluator'):
        repo.transition(row['id'], 'READY', 'RUNNING', {'approved_experiments': ['a' * 32]})


def test_planner_ranks_persisted_next_actions_and_records_idempotent_decision(tmp_path):
    from research.planner import AutonomousResearchPlanner
    store = Store(tmp_path / 'phase5-planner.sqlite', owner='owner-a')
    store.setup()
    with store.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES ('owner-a','planner@example.test','x','now')")
    session = SessionRepository(store).create('Compare optimizer methods on a frozen dataset')
    planner = AutonomousResearchPlanner(store)
    first = planner.plan_next(session['id'])
    again = planner.plan_next(session['id'])
    assert first['selected_action']['kind'] == 'DEFINE_HYPOTHESIS'
    assert first['decision_id'] == again['decision_id']
    assert first == again
    events = SessionRepository(store).events(session['id'])
    decisions = [row for row in events if row['actor'] == 'research-planner']
    assert len(decisions) == 1
    assert decisions[0]['payload']['selected_action'] == first['selected_action']


def test_planner_uses_existing_hypothesis_and_explains_protocol_blocker(tmp_path):
    from research.planner import AutonomousResearchPlanner
    from research.orchestrator import Orchestrator
    store = Store(tmp_path / 'phase5-planner.sqlite', owner='owner-a')
    store.setup()
    with store.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES ('owner-a','planner@example.test','x','now')")
    session = SessionRepository(store).create('Compare two methods')
    hypothesis = Orchestrator(store).add_hypothesis(session['id'], 'Method A improves loss', 'method', 'loss', 'baseline', 'lower', .02)
    decision = AutonomousResearchPlanner(store).plan_next(session['id'])
    assert decision['selected_action']['kind'] == 'CAPTURE_SOURCE_SNAPSHOT'
    assert hypothesis['id'] in decision['selected_action']['evidence_ids']
    assert any(row['kind'] == 'DESIGN_EXPERIMENT' and not row['eligible'] for row in decision['candidates'])


def test_phase5_session_api_requires_auth_and_creates_assisted_session(tmp_path):
    with TestClient(create_app(tmp_path / 'phase5-api.sqlite', False)) as client:
        assert client.get('/api/v1/research/sessions').status_code == 401
        response = client.post('/api/v1/auth/register', json={'email': 'phase5@example.test', 'password': 'research-passphrase-2026', 'confirm_password': 'research-passphrase-2026'})
        assert response.status_code == 201
        client.headers['X-CSRF-Token'] = response.json()['csrfToken']
        created = client.post('/api/v1/research/sessions', json={'goal': 'Reproduce a fixed benchmark comparison', 'budget': {'max_experiments': 2, 'max_trials': 4, 'cpu_seconds': 60, 'wall_seconds': 60, 'memory_bytes': 100_000_000, 'max_concurrent_jobs': 1}})
        assert created.status_code == 201, created.text
        assert created.json()['mode'] == 'ASSISTED'
        assert created.json()['state'] == 'CREATED'
        assert client.get('/api/v1/research/sessions/' + created.json()['id']).status_code == 200
