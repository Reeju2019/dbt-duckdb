import os

import pytest
from dbt.tests.util import relation_from_name, run_dbt

# A CSV file has no types, so read_csv has to guess them from the text. Each of these
# values is changed by the guess: the codes become numbers, and the price a DOUBLE.
VALUES_SQL = """
select 1::smallint as id, '1e5' as code, 'true' as flag,
       12345678901234567.89::decimal(20,2) as price, [1, 2] as sizes
"""
VALUES_TYPES = {
    "id": "SMALLINT",
    "code": "VARCHAR",
    "flag": "VARCHAR",
    "price": "DECIMAL(20,2)",
    # nested columns are read back as text, as before
    "sizes": "VARCHAR",
}
VALUES_ROW = (1, "1e5", "true", "12345678901234567.89", "[1, 2]")


def csv_model(sql, extra=""):
    return '{{ config(materialized="external", format="csv"%s) }}\n%s' % (extra, sql)


# read_csv only looks at the first rows, where every code is a number
LATE_TEXT_SQL = """
select case when i < 30000 then i::varchar else 'A' || i end as code from range(30001) t(i)
"""

# the first run writes another partition than the second one, and without the note
NEW_COLUMN_SQL = """
{% if var("second_run", false) %}
select 2 as part, '2e5' as code, 'new' as note
{% else %}
select 1 as part, '1e5' as code
{% endif %}
"""

schema_yml = """
version: 2
models:
  - name: late_text
    columns:
      - name: code
        data_tests:
          - not_null
"""


class TestExternalCsvTypes:
    @pytest.fixture(scope="class")
    def dbt_profile_target(self, dbt_profile_target, tmp_path_factory):
        extroot = str(tmp_path_factory.getbasetemp() / "csv_types")
        os.mkdir(extroot)
        dbt_profile_target["external_root"] = extroot
        return dbt_profile_target

    @pytest.fixture(scope="class")
    def models(self):
        return {
            "plain.sql": csv_model(VALUES_SQL),
            "headerless.sql": csv_model(VALUES_SQL, ', options={"header": 0}'),
            "partitioned.sql": csv_model(VALUES_SQL, ', options={"partition_by": "id"}'),
            "empty.sql": csv_model(f"select * from ({VALUES_SQL}) where false"),
            "late_text.sql": csv_model(LATE_TEXT_SQL),
            "read_options.sql": csv_model(
                VALUES_SQL,
                ', csv_read_options={"auto_detect": true, "types": {"flag": "BOOLEAN"}}',
            ),
            "new_column.sql": csv_model(
                NEW_COLUMN_SQL, ', options={"partition_by": "part", "overwrite_or_ignore": true}'
            ),
            "schema.yml": schema_yml,
        }

    def column_types(self, project, name):
        relation = relation_from_name(project.adapter, name)
        return {row[0]: row[1] for row in project.run_sql(f"describe {relation}", fetch="all")}

    def test_csv_types(self, project):
        assert len(run_dbt()) == 7

        for name in ("plain", "headerless", "partitioned"):
            assert self.column_types(project, name) == VALUES_TYPES, name
            relation = relation_from_name(project.adapter, name)
            row = project.run_sql(
                f"select id, code, flag, price::varchar, sizes from {relation}", fetch="one"
            )
            assert tuple(row) == VALUES_ROW, name

        assert self.column_types(project, "empty") == VALUES_TYPES
        relation = relation_from_name(project.adapter, "empty")
        assert project.run_sql(f"select count(*) from {relation}", fetch="one")[0] == 0

        # before, every query on the code failed: "Could not convert string "A30000""
        relation = relation_from_name(project.adapter, "late_text")
        row = project.run_sql(f"select count(code), max(code) from {relation}", fetch="one")
        assert tuple(row) == (30001, "A30000")
        assert len(run_dbt(["test"])) == 1

        # types in the read options are kept as they are
        assert self.column_types(project, "read_options")["flag"] == "BOOLEAN"

    def test_older_file_without_a_new_column(self, project):
        run_dbt(["run", "--select", "new_column"])
        run_dbt(["run", "--select", "new_column", "--vars", "{second_run: true}"])
        relation = relation_from_name(project.adapter, "new_column")
        rows = project.run_sql(f"select part, code from {relation} order by part", fetch="all")
        assert [tuple(row) for row in rows] == [(1, "1e5"), (2, "2e5")]


class TestUpstreamCsvTypes:
    """register_upstream_external_models reads the files back with the same types."""

    @pytest.fixture(scope="class")
    def dbt_profile_target(self, dbt_profile_target, tmp_path_factory):
        extroot = str(tmp_path_factory.getbasetemp() / "csv_types_upstream")
        os.mkdir(extroot)
        dbt_profile_target["external_root"] = extroot
        return dbt_profile_target

    @pytest.fixture(scope="class")
    def project_config_update(self):
        return {"on-run-start": ["{{ register_upstream_external_models() }}"]}

    @pytest.fixture(scope="class")
    def models(self):
        partitioned = ', options={"partition_by": "id"}'
        return {
            "upstream.sql": csv_model(VALUES_SQL),
            "upstream_partitioned.sql": csv_model(VALUES_SQL, partitioned),
            "downstream.sql": "select id, code, price from {{ ref('upstream') }} union all "
            "select id, code, price from {{ ref('upstream_partitioned') }}",
            "schema.yml": """
version: 2
models:
  - name: upstream
    columns: &columns
      - {name: id, data_type: smallint}
      - {name: code, data_type: varchar}
      - {name: price, data_type: "decimal(20,2)"}
  - name: upstream_partitioned
    columns: *columns
""",
        }

    def check_downstream(self, project):
        run_dbt(["run", "--select", "downstream"])
        relation = relation_from_name(project.adapter, "downstream")
        rows = project.run_sql(f"select id, code, price::varchar from {relation}", fetch="all")
        assert [tuple(row) for row in rows] == [(1, "1e5", "12345678901234567.89")] * 2

    def flag_type(self, project):
        relation = relation_from_name(project.adapter, "upstream")
        return dict(row[:2] for row in project.run_sql(f"describe {relation}", fetch="all"))[
            "flag"
        ]

    def test_upstream_csv_types(self, project):
        run_dbt()
        # the types come from the views, also for "flag", which has no data_type
        self.check_downstream(project)
        assert self.flag_type(project) == "VARCHAR"

        # without the views, as in a new in-memory database, they come from the YAML
        for name in ("downstream", "upstream", "upstream_partitioned"):
            relation = relation_from_name(project.adapter, name)
            project.run_sql(f"drop view if exists {relation}")
        self.check_downstream(project)
        assert self.flag_type(project) == "BOOLEAN"
