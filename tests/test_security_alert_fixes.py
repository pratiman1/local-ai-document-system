"""Guards for the problems code scanning reported on the preview, sign-up and NyayaFlow roles."""

from nyayaflow.mobile_clerk import get_role_permissions
from nyayaflow.rbac import LegalRole, normalize_legal_role
from services.output_viewer import extract_structured_preview


def test_scripts_in_an_uploaded_page_cannot_run():
    html = extract_structured_preview(b"<script>alert(1)</script>", "a.html")["html"]
    assert html.startswith("<meta http-equiv=\"Content-Security-Policy\"") and "default-src 'none'" in html


def test_a_client_has_no_office_permission():
    perms = get_role_permissions("client")
    assert not any(value for name, value in perms.items() if name != "role")


def test_a_clerk_or_client_without_a_persona_is_not_made_an_advocate():
    assert normalize_legal_role(None, fallback_app_role="clerk") == LegalRole.COURT_CLERK.value
    assert normalize_legal_role(None, fallback_app_role="client") == LegalRole.CLIENT.value
