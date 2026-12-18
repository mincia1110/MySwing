"""Optional motion and coaching artifacts."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "004_pose3d_keyframes_coaching"
down_revision = "003_unique_video_file_key"
branch_labels = None
depends_on = None

_COLUMNS = ("pose3d_data", "keyframes_data", "coaching_data")


def upgrade() -> None:
    for name in _COLUMNS:
        op.add_column("analysis_results", sa.Column(name, JSONB, nullable=True))


def downgrade() -> None:
    for name in reversed(_COLUMNS):
        op.drop_column("analysis_results", name)
