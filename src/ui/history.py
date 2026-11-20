"""Chainlit presentation adapter. Django owns all persistent state."""

from uuid import uuid4
from chainlit.data.base import BaseDataLayer
from chainlit.types import PageInfo, PaginatedResponse
from chainlit.user import PersistedUser
from src.ui.client import ClientError, part


def source_panels(thread, previews):
    for index, row in enumerate(previews, 1):
        version = part(row["version"])
        position = int(row["position"])
        yield dict(
            id=str(uuid4()),
            name=f"Source {index} · page {int(row['page'])}",
            url=f"/chronicle/passage/{part(thread)}/{version}/{position}",
            language="text",
            display="side",
        )


class History(BaseDataLayer):
    def __init__(self, current):
        self.current = current

    async def get_user(self, identifier):
        client = self.current()
        if client.owner != identifier:
            return None
        return PersistedUser(
            id=identifier, identifier=identifier, createdAt=client.created
        )

    async def create_user(self, user):
        return await self.get_user(user.identifier)

    def summary(self, row):
        owner = self.current().owner
        return dict(
            id=row["id"],
            name=row["title"],
            createdAt=row["created"],
            userId=owner,
            userIdentifier=owner,
            tags=[],
            metadata={},
            steps=[],
            elements=[],
        )

    async def list_threads(self, pagination, filters):
        client = self.current()
        if filters.userId != client.owner:
            raise PermissionError("Wrong account")
        result = await client.request("GET", "threads")
        items = [
            self.summary(r)
            for r in result["threads"]
            if r["title"] != "New chat"
            and (
                not filters.search or filters.search.casefold() in r["title"].casefold()
            )
        ]
        if pagination.cursor:
            index = next(
                (i for i, x in enumerate(items) if x["id"] == pagination.cursor),
                len(items),
            )
            items = items[index + 1 :]
        page = items[: pagination.first]
        return PaginatedResponse(
            pageInfo=PageInfo(
                len(items) > len(page),
                page[0]["id"] if page else None,
                page[-1]["id"] if page else None,
            ),
            data=page,
        )

    async def get_thread(self, thread_id):
        try:
            data = await self.current().history(thread_id)
        except ClientError as error:
            if error.status == 404:
                return None
            raise
        thread = self.summary({**data, "id": thread_id})
        thread["steps"] = data["steps"]
        thread["elements"] = [
            {**item, "url": f"/chronicle/download/{part(thread_id)}/{part(item['id'])}"}
            for item in data["files"]
        ]
        for step in thread["steps"]:
            meta = step.get("metadata") or {}
            if step.get("type") != "assistant_message":
                continue
            if meta.get("historical"):
                step["output"] = (
                    "**Historical reply · check the current source before using it.**\n\n"
                    + step["output"]
                )
                continue
            for panel in source_panels(thread_id, meta.get("previews", [])):
                thread["elements"].append(
                    dict(panel, type="text", threadId=thread_id, forId=step["id"])
                )
                step["output"] += "\n\n" + panel["name"]
        return thread

    async def get_thread_author(self, thread_id):
        if await self.get_thread(thread_id):
            return self.current().owner
        return ""

    async def update_thread(
        self, thread_id, name=None, user_id=None, metadata=None, tags=None
    ):
        if not name and not user_id:
            return
        client = self.current()
        if user_id and user_id != client.owner:
            raise PermissionError("Wrong account")
        if name:
            await client.ensure(thread_id)
            await client.request(
                "PATCH", f"threads/{part(thread_id)}", json={"title": str(name)[:120]}
            )
        # Client runtime objects, environment and chat settings must never be
        # serialized by Chainlit. Settings are restored from the API on resume.

    async def delete_thread(self, thread_id):
        await self.current().request(
            "DELETE",
            f"threads/{part(thread_id)}",
            headers={"X-Confirm-Purge": thread_id},
        )

    async def create_step(self, step_dict):
        # Chainlit emits transient progress and errors too. Only the backend
        # creates a user/answer pair, atomically with the successful operation.
        return None

    async def update_step(self, step_dict):
        favorite = (step_dict.get("metadata") or {}).get("favorite")
        if type(favorite) is bool:
            await self.current().request(
                "PATCH",
                f"threads/{part(step_dict['threadId'])}/steps/{part(step_dict['id'])}",
                json={"favorite": favorite},
            )

    async def delete_step(self, step_id):
        from chainlit.context import get_context

        thread = part(get_context().session.thread_id)
        await self.current().request(
            "DELETE",
            f"threads/{thread}/steps/{part(step_id)}",
            headers={"X-Confirm-Purge": step_id},
        )

    async def upsert_feedback(self, feedback):
        target = (
            f"threads/{part(feedback.threadId)}/steps/{part(feedback.forId)}/feedback"
        )
        response = await self.current().request(
            "PUT",
            target,
            json={"value": feedback.value, "comment": feedback.comment or ""},
        )
        return response["id"]

    async def delete_feedback(self, feedback_id):
        await self.current().request("DELETE", f"feedback/{part(feedback_id)}")
        return True

    async def get_favorite_steps(self, user_id):
        client = self.current()
        if user_id != client.owner:
            raise PermissionError("Wrong account")
        return (await client.request("GET", "favorites"))["steps"]

    async def get_element(self, thread_id, element_id):
        record = await self.get_thread(thread_id)
        if record:
            return next((f for f in record["elements"] if f["id"] == element_id), None)

    async def create_element(self, element):
        # File handles are issued by the upload and turn endpoints.
        return None

    async def delete_element(self, element_id, thread_id=None):
        if thread_id:
            await self.current().request(
                "DELETE",
                f"threads/{part(thread_id)}/files/{part(element_id)}",
                headers={"X-Confirm-Purge": element_id},
            )

    async def build_debug_url(self):
        return ""

    async def close(self):
        pass
