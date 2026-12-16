import json

from tests.helpers import AppTestCase, pdf_bytes, upload

ROLE = "Build reliable internal applications using Python.\nNice to have: Docker."


class RequirementReviewTests(AppTestCase):
    def preview(self, role=ROLE, must_have=None):
        return self.client.post("/api/v1/requirements/preview", json={"job_description": role, "must_have": must_have or []})

    def test_preview_classifies_requirements_without_a_screening(self):
        self.login()
        response = self.client.post("/api/v1/requirements/preview", json={"job_description": ROLE},
                                    headers={"X-CSRF-Token": self.csrf()})
        assert response.status_code == 200
        requirements = {r["label"]: r["cls"] for r in response.get_json()["requirements"]}
        assert requirements == {"Python": "general", "Docker": "preferred"}
        assert self.client.get("/api/v1/stats").get_json()["screenings"] == 0

    def test_choice_is_used_by_the_engine_and_retained_on_saved_review(self):
        r = next(item for item in self.preview().get_json()["requirements"] if item["label"] == "Docker")
        self.login()
        response = self.screen(files=[upload("candidate.pdf", pdf_bytes())], token=self.csrf(), job_description=ROLE,
                               requirement_classes=json.dumps({r["id"]: {"label": r["label"], "class": "mandatory"}}))
        assert response.status_code == 201
        data = response.get_json()
        assert data["candidates"][0]["breakdown"]["mandatory"]["total"] == 1
        assert next(item for item in data["requirements"] if item["id"] == r["id"])["extras"]["reviewed"]
        saved = self.client.get(f"/api/v1/screenings/{data['screening_id']}").get_json()
        assert saved["mandatory_policy"] == "flag"
        assert saved["requirements"] == data["requirements"]

    def test_preview_and_review_reject_invalid_or_stale_data(self):
        assert self.preview("too short").status_code == 400
        response = self.screen(files=[upload("candidate.pdf", pdf_bytes())], job_description=ROLE,
                               requirement_classes=json.dumps({"r1": {"label": "Unrelated skill", "class": "mandatory"}}))
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == "invalid_requirements"

    def test_manual_must_have_cannot_be_demoted_by_preview(self):
        req = self.preview(must_have=["Python"]).get_json()["requirements"][0]
        response = self.screen(files=[upload("candidate.pdf", pdf_bytes())], job_description=ROLE, must_have=["Python"],
                               requirement_classes=json.dumps({req["id"]: {"label": req["label"], "class": "preferred"}}))
        assert response.status_code == 400
