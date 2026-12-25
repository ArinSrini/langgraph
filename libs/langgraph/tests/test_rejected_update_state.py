"""An `update_state` that is rejected must leave the thread as it was."""

import operator
from dataclasses import dataclass
from typing import Annotated, Any

import pytest
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.channels.delta import DeltaChannel
from langgraph.channels.last_value import LastValue
from langgraph.errors import InvalidUpdateError
from langgraph.graph import START, StateGraph
from langgraph.pregel import NodeBuilder, Pregel
from langgraph.types import Command, StateUpdate, interrupt

pytestmark = pytest.mark.anyio

CONFIG: Any = {"configurable": {"thread_id": "1"}}


def _sorted_extend(current: list, writes: list) -> list:
    return sorted([*current, *(item for write in writes for item in write)])


class _State(TypedDict, total=False):
    status: str
    items: Annotated[list, operator.add]


def _paused_before_b(checkpointer: BaseCheckpointSaver) -> Any:
    builder = StateGraph(_State)
    builder.add_node("a", lambda _: {"status": "a"})
    builder.add_node("b", lambda _: {"status": "b", "items": ["b ran"]})
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    return builder.compile(checkpointer=checkpointer, interrupt_before=["b"])


# Two updates of one step that set the same plain key.
CONFLICT = [[StateUpdate({"status": "x"}, "b"), StateUpdate({"status": "y"}, "b")]]


def test_a_conflicting_update_leaves_the_node_pending(
    sync_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _paused_before_b(sync_checkpointer)
    graph.invoke({"status": "new"}, CONFIG)
    before = graph.get_state(CONFIG)
    assert before.next == ("b",)

    with pytest.raises(InvalidUpdateError):
        graph.bulk_update_state(CONFIG, CONFLICT)

    assert graph.get_state(CONFIG) == before
    assert graph.invoke(None, CONFIG) == {"status": "b", "items": ["b ran"]}


async def test_a_conflicting_update_leaves_the_node_pending_async(
    async_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _paused_before_b(async_checkpointer)
    await graph.ainvoke({"status": "new"}, CONFIG)
    before = await graph.aget_state(CONFIG)
    assert before.next == ("b",)

    with pytest.raises(InvalidUpdateError):
        await graph.abulk_update_state(CONFIG, CONFLICT)

    assert await graph.aget_state(CONFIG) == before
    assert await graph.ainvoke(None, CONFIG) == {"status": "b", "items": ["b ran"]}


def _asks_for_approval(checkpointer: BaseCheckpointSaver) -> Any:
    builder = StateGraph(_State)
    builder.add_node("approve", lambda _: {"status": interrupt("ok?")})
    builder.add_edge(START, "approve")
    return builder.compile(checkpointer=checkpointer)


def test_an_interrupted_node_can_resume_after_a_reducer_error(
    sync_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _asks_for_approval(sync_checkpointer)
    graph.invoke({"items": ["i"]}, CONFIG)
    before = graph.get_state(CONFIG)

    with pytest.raises(TypeError):
        graph.update_state(CONFIG, {"items": "not a list"}, as_node="approve")

    assert graph.get_state(CONFIG) == before
    resumed = graph.invoke(Command(resume="yes"), CONFIG)
    assert resumed == {"status": "yes", "items": ["i"]}


async def test_an_interrupted_node_can_resume_after_a_reducer_error_async(
    async_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _asks_for_approval(async_checkpointer)
    await graph.ainvoke({"items": ["i"]}, CONFIG)
    before = await graph.aget_state(CONFIG)

    with pytest.raises(TypeError):
        await graph.aupdate_state(CONFIG, {"items": "not a list"}, as_node="approve")

    assert await graph.aget_state(CONFIG) == before
    resumed = await graph.ainvoke(Command(resume="yes"), CONFIG)
    assert resumed == {"status": "yes", "items": ["i"]}


def _delta_input_graph(
    checkpointer: BaseCheckpointSaver, reducer: Any = _sorted_extend
) -> Pregel:
    node = NodeBuilder().subscribe_only("go").do(lambda _: [2]).write_to("log")
    return Pregel(
        nodes={"n": node},
        channels={
            "log": DeltaChannel(reducer),
            "plain": BinaryOperatorAggregate(list, operator.add),
            "go": LastValue(int),
        },
        input_channels=["log", "plain", "go"],
        output_channels=["log"],
        checkpointer=checkpointer,
    )


def test_the_input_after_a_rejected_one_is_kept(
    sync_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _delta_input_graph(sync_checkpointer)
    graph.invoke({"log": [0], "go": 1}, CONFIG)
    before = sync_checkpointer.get_tuple(CONFIG)

    with pytest.raises(TypeError):
        graph.update_state(CONFIG, {"plain": 1}, as_node="__input__")

    assert sync_checkpointer.get_tuple(CONFIG) == before
    graph.invoke({"log": [7], "go": 1}, CONFIG)
    assert graph.get_state(CONFIG).values["log"] == [0, 2, 2, 7]


async def test_the_input_after_a_rejected_one_is_kept_async(
    async_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _delta_input_graph(async_checkpointer)
    await graph.ainvoke({"log": [0], "go": 1}, CONFIG)
    before = await async_checkpointer.aget_tuple(CONFIG)

    with pytest.raises(TypeError):
        await graph.aupdate_state(CONFIG, {"plain": 1}, as_node="__input__")

    assert await async_checkpointer.aget_tuple(CONFIG) == before
    await graph.ainvoke({"log": [7], "go": 1}, CONFIG)
    assert (await graph.aget_state(CONFIG)).values["log"] == [0, 2, 2, 7]


def _merge(current: dict, writes: list) -> dict:
    """Keeps the list of the first write to a key and extends it with the next."""
    merged = dict(current)
    for write in writes:
        for key, items in write.items():
            if key in merged:
                merged[key].extend(items)
            else:
                merged[key] = items
    return merged


class _MergeState(TypedDict):
    delta: Annotated[dict, DeltaChannel(_merge)]


def _two_writers(checkpointer: BaseCheckpointSaver) -> Any:
    builder = StateGraph(_MergeState)
    builder.add_node("a", lambda _: None)
    builder.add_node("b", lambda _: None)
    builder.add_edge(START, "a")
    builder.add_edge(START, "b")
    return builder.compile(checkpointer=checkpointer, interrupt_before=["a", "b"])


def _merge_updates() -> list[list[StateUpdate]]:
    return [
        [
            StateUpdate({"delta": {"k": [1]}}, "a"),
            StateUpdate({"delta": {"k": [2]}}, "b"),
        ]
    ]


def test_an_update_is_saved_as_given_if_its_reducer_changes_it(
    sync_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _two_writers(sync_checkpointer)
    graph.invoke({"delta": {}}, CONFIG)
    parent = graph.get_state(CONFIG).config

    graph.bulk_update_state(CONFIG, _merge_updates())

    assert graph.get_state(CONFIG).values == {"delta": {"k": [1, 2]}}
    assert [task.result for task in graph.get_state(parent).tasks] == [
        {"delta": {"k": [1]}},
        {"delta": {"k": [2]}},
    ]


async def test_an_update_is_saved_as_given_if_its_reducer_changes_it_async(
    async_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _two_writers(async_checkpointer)
    await graph.ainvoke({"delta": {}}, CONFIG)
    parent = (await graph.aget_state(CONFIG)).config

    await graph.abulk_update_state(CONFIG, _merge_updates())

    assert (await graph.aget_state(CONFIG)).values == {"delta": {"k": [1, 2]}}
    assert [task.result for task in (await graph.aget_state(parent)).tasks] == [
        {"delta": {"k": [1]}},
        {"delta": {"k": [2]}},
    ]


def _newest_first(current: list, writes: list) -> list:
    """Extends the write itself."""
    for write in writes:
        write.extend(current)
        current = write
    return current


def test_an_input_is_saved_as_given_if_its_reducer_changes_it(
    sync_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _delta_input_graph(sync_checkpointer, _newest_first)
    graph.update_state(CONFIG, {"log": [1]}, as_node="__input__")
    graph.update_state(CONFIG, {"log": [2]}, as_node="__input__")

    assert graph.get_state(CONFIG).values["log"] == [2, 1]


async def test_an_input_is_saved_as_given_if_its_reducer_changes_it_async(
    async_checkpointer: BaseCheckpointSaver,
) -> None:
    graph = _delta_input_graph(async_checkpointer, _newest_first)
    await graph.aupdate_state(CONFIG, {"log": [1]}, as_node="__input__")
    await graph.aupdate_state(CONFIG, {"log": [2]}, as_node="__input__")

    assert (await graph.aget_state(CONFIG)).values["log"] == [2, 1]


@dataclass
class _NotCopyable:
    value: int

    def __deepcopy__(self, memo: dict) -> Any:
        raise TypeError("not copyable")


def test_an_update_that_cannot_be_copied_is_accepted() -> None:
    graph = _two_writers(InMemorySaver())
    graph.invoke({"delta": {}}, CONFIG)

    graph.update_state(CONFIG, {"delta": {"k": [_NotCopyable(1)]}}, as_node="a")

    assert graph.get_state(CONFIG).values["delta"] == {"k": [_NotCopyable(1)]}
