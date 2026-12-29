//! Block 0 contract and protocol validation tests for `memory-proto`.

use std::path::PathBuf;

use anyhow::Context;
use chrono::{Duration, Utc};
use memory_proto::config::ProtocolLimits;
use memory_proto::errors::MemoryProtoError;
use memory_proto::{
    BankMount, CallerIdentity, EntryKind, ForgetRequest, LinkRequest, MountMode, RecallMode,
    RecallRequest, RelType, RememberRequest, TrustTier, validate_bank_id,
};
use rstest::rstest;
use serde_json::Value;

#[test]
fn contract_v2_json_should_declare_all_five_operations_strictly() -> anyhow::Result<()> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let contract_path = manifest_dir.join("../../contracts/memory.v2.json");
    let raw = std::fs::read_to_string(&contract_path)
        .with_context(|| format!("failed to read {}", contract_path.display()))?;
    let doc: Value = serde_json::from_str(&raw).context("contract is not valid JSON")?;

    assert_eq!(doc["port"], "MemoryV2");
    let ops = doc["operations"]
        .as_object()
        .context("operations must be an object")?;
    for required_op in ["list-banks", "recall", "remember", "forget", "link"] {
        anyhow::ensure!(
            ops.contains_key(required_op),
            "missing required operation '{required_op}'"
        );
        assert_eq!(
            ops[required_op]["input"]["additionalProperties"],
            Value::Bool(false),
            "operation '{required_op}' must forbid additional input properties"
        );
    }
    Ok(())
}

#[test]
fn remember_request_should_reject_forged_trust_tier_or_role_fields() {
    let forged_trust = r#"{
        "bank": "infra/repo-docs",
        "key": "kb:doc#intro",
        "value": "hello",
        "source": "docs/overview.md#L1-L5",
        "revision": "rev1",
        "trust_tier": "authoritative"
    }"#;
    let err = serde_json::from_str::<RememberRequest>(forged_trust);
    assert!(
        err.is_err(),
        "forged trust_tier must fail serde deserialization"
    );

    let forged_role = r#"{
        "role": "writer",
        "bank": "infra/repo-docs",
        "key": "kb:doc#intro",
        "value": "hello",
        "source": "docs/overview.md#L1-L5",
        "revision": "rev1"
    }"#;
    let role_err = serde_json::from_str::<RememberRequest>(forged_role);
    assert!(
        role_err.is_err(),
        "self-asserted role must fail serde deserialization"
    );
}

#[test]
fn link_request_should_reject_unknown_rel_type_enum() {
    let bad_rel = r#"{
        "bank": "infra/repo-docs",
        "from_key": "a",
        "rel_type": "executes",
        "to_bank": "infra/repo-docs",
        "to_key": "b",
        "source": "docs/a.md",
        "revision": "r1"
    }"#;
    let err = serde_json::from_str::<LinkRequest>(bad_rel);
    assert!(err.is_err(), "unknown rel_type enum must be rejected");
}

#[rstest]
#[case("infra/repo-docs", true)]
#[case("run/8421/scratch", true)]
#[case("org.curated_v2", true)]
#[case("", false)]
#[case("   ", false)]
#[case("../escape", false)]
#[case("infra/../secret", false)]
#[case("/leading-slash", false)]
#[case("trailing-slash/", false)]
#[case("UPPER/CASE", false)]
#[case("bad space", false)]
fn bank_id_validator_should_enforce_path_grammar(#[case] bank: &str, #[case] valid: bool) {
    let res = validate_bank_id(bank);
    assert_eq!(
        res.is_ok(),
        valid,
        "unexpected result for bank '{bank}': {res:?}"
    );
}

#[test]
fn remember_request_should_reject_empty_fields_oversized_body_and_inverted_window() {
    let limits = ProtocolLimits::standard();
    let now = Utc::now();

    let empty_source = RememberRequest {
        run_id: None,
        bank: "infra/repo-docs".into(),
        key: "k1".into(),
        value: "body".into(),
        kind: EntryKind::DocChunk,
        source: "   ".into(),
        revision: "rev1".into(),
        metadata: None,
        valid_from: None,
        valid_to: None,
        superseded_by: None,
    };
    assert!(matches!(
        empty_source.validate(&limits),
        Err(MemoryProtoError::EmptyField { field: "source" })
    ));

    let oversized = RememberRequest {
        run_id: None,
        bank: "infra/repo-docs".into(),
        key: "k1".into(),
        value: "x".repeat(limits.max_entry_value_bytes + 1),
        kind: EntryKind::Fact,
        source: "docs/a.md".into(),
        revision: "rev1".into(),
        metadata: None,
        valid_from: None,
        valid_to: None,
        superseded_by: None,
    };
    assert!(matches!(
        oversized.validate(&limits),
        Err(MemoryProtoError::PayloadTooLarge { field: "value", .. })
    ));

    let inverted_window = RememberRequest {
        run_id: None,
        bank: "run/1/scratch".into(),
        key: "k1".into(),
        value: "body".into(),
        kind: EntryKind::Observation,
        source: "run/1".into(),
        revision: "t1".into(),
        metadata: None,
        valid_from: Some(now),
        valid_to: Some(now - Duration::seconds(5)),
        superseded_by: None,
    };
    assert!(matches!(
        inverted_window.validate(&limits),
        Err(MemoryProtoError::InvalidValidityWindow)
    ));
}

#[test]
fn recall_request_should_reject_missing_target_and_out_of_range_bounds() {
    let limits = ProtocolLimits::standard();

    let no_target = RecallRequest {
        run_id: None,
        key: None,
        query: Some("   ".into()),
        banks: None,
        kinds: None,
        min_trust: None,
        mode: RecallMode::Hybrid,
        expand_hops: 0,
        include_expired: false,
        include_superseded: false,
        limit: 5,
    };
    assert!(matches!(
        no_target.validate(&limits),
        Err(MemoryProtoError::MissingRecallTarget)
    ));

    let too_many_results = RecallRequest {
        run_id: None,
        key: None,
        query: Some("vault".into()),
        banks: None,
        kinds: None,
        min_trust: None,
        mode: RecallMode::Hybrid,
        expand_hops: 0,
        include_expired: false,
        include_superseded: false,
        limit: limits.max_recall_limit + 1,
    };
    assert!(matches!(
        too_many_results.validate(&limits),
        Err(MemoryProtoError::OutOfRange { field: "limit", .. })
    ));

    let too_deep = RecallRequest {
        run_id: None,
        key: Some("k1".into()),
        query: None,
        banks: Some(vec!["infra/repo-docs".into()]),
        kinds: None,
        min_trust: None,
        mode: RecallMode::Hybrid,
        expand_hops: limits.max_expand_hops + 1,
        include_expired: false,
        include_superseded: false,
        limit: 5,
    };
    assert!(matches!(
        too_deep.validate(&limits),
        Err(MemoryProtoError::OutOfRange {
            field: "expand_hops",
            ..
        })
    ));
}

#[test]
fn forget_and_link_requests_should_reject_empty_fields_and_bad_banks() {
    let bad_forget = ForgetRequest {
        run_id: None,
        bank: "../bad".into(),
        key: "k1".into(),
    };
    assert!(matches!(
        bad_forget.validate(),
        Err(MemoryProtoError::InvalidBankId { .. })
    ));

    let bad_link = LinkRequest {
        run_id: None,
        bank: "infra/repo-docs".into(),
        from_key: "".into(),
        rel_type: RelType::References,
        to_bank: "infra/repo-docs".into(),
        to_key: "k2".into(),
        source: "docs/a.md".into(),
        revision: "r1".into(),
    };
    assert!(matches!(
        bad_link.validate(),
        Err(MemoryProtoError::EmptyField { field: "from_key" })
    ));
}

#[test]
fn caller_identity_should_enforce_bank_mount_permissions_and_trust_ordering() {
    assert!(TrustTier::Authoritative > TrustTier::Trusted);
    assert!(TrustTier::Trusted > TrustTier::Inferred);
    assert!(TrustTier::Inferred > TrustTier::Untrusted);

    let caller = CallerIdentity {
        principal: "sandy:run-8421".into(),
        role: "worker".into(),
        trust_stamp: TrustTier::Untrusted,
        run_id: Some("run-8421".into()),
        mounts: vec![
            BankMount {
                bank: "infra/repo-docs".into(),
                mode: MountMode::Ro,
            },
            BankMount {
                bank: "run/8421/scratch".into(),
                mode: MountMode::Rw,
            },
        ],
    };
    assert!(caller.can_read("infra/repo-docs"));
    assert!(!caller.can_write("infra/repo-docs"));
    assert!(caller.can_read("run/8421/scratch"));
    assert!(caller.can_write("run/8421/scratch"));
    assert!(!caller.can_read("org/private"));
    assert!(!caller.can_write("org/private"));
}
