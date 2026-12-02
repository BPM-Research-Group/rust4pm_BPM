//! Footprint-based OCPT conformance (control flow, multiplicity, identity).
//!
//! This follows the Python implementation in
//! `OCPT-Conformance-Checking/src/conformance.py` and its helpers,
//! while reusing Rust abstractions where available. Comments note
//! deviations from the paper where the Python implementation differs.

use std::collections::{HashMap, HashSet};

use crate::conformance::object_centric::object_centric_language_abstraction::{
    invert_ob_type_map, log_unsupported_identity_pattern, IdentityPattern, OCLanguageAbstraction,
};
use crate::core::event_data::object_centric::linked_ocel::IndexLinkedOCEL;
use crate::core::process_models::object_centric::ocpt::object_centric_process_tree_struct::OCPT;
use crate::core::process_models::object_centric::ocpt::{EventType, ObjectType};
type MultiplicityMap = HashMap<EventType, HashSet<ObjectType>>;

/// Footprint-based conformance scores for control-flow, multiplicity, and identity dimensions.
#[derive(Debug, Clone)]
pub struct FootprintConformance {
    /// Fitness score for control-flow patterns.
    pub control_fitness: f64,
    /// Precision score for control-flow patterns.
    pub control_precision: f64,
    /// Fitness score for multiplicity patterns.
    pub multiplicity_fitness: f64,
    /// Precision score for multiplicity patterns.
    pub multiplicity_precision: f64,
    /// Fitness score for identity-relation patterns.
    pub identity_fitness: f64,
    /// Precision score for identity-relation patterns.
    pub identity_precision: f64,
    /// Average fitness across control-flow, multiplicity, and identity scores.
    pub overall_fitness: f64,
    /// Average precision across control-flow, multiplicity, and identity scores.
    pub overall_precision: f64,
}

/// Computes footprint-based conformance between an OCEL log and an OCPT model.
pub fn compute_footprint_conformance(locel: &IndexLinkedOCEL, ocpt: &OCPT) -> FootprintConformance {
    let log_abs = OCLanguageAbstraction::create_from_ocel(locel);
    let model_abs = OCLanguageAbstraction::create_from_oc_process_tree(ocpt);
    compute_footprint_conformance_abstractions(&log_abs, &model_abs)
}

/// Computes footprint-based conformance between two abstractions.
pub fn compute_footprint_conformance_abstractions(
    log_abs: &OCLanguageAbstraction,
    model_abs: &OCLanguageAbstraction,
) -> FootprintConformance {
    let log_rel = invert_ob_type_map(&log_abs.related_ev_type_per_ob_type);
    let model_rel = invert_ob_type_map(&model_abs.related_ev_type_per_ob_type);
    let log_div = invert_ob_type_map(&log_abs.divergent_ev_type_per_ob_type);
    let model_div = invert_ob_type_map(&model_abs.divergent_ev_type_per_ob_type);
    let log_con = invert_ob_type_map(&log_abs.convergent_ev_type_per_ob_type);
    let model_con = invert_ob_type_map(&model_abs.convergent_ev_type_per_ob_type);
    let log_def = invert_ob_type_map(&log_abs.deficient_ev_type_per_ob_type);
    let model_def = invert_ob_type_map(&model_abs.deficient_ev_type_per_ob_type);
    let log_opt = invert_ob_type_map(&log_abs.optional_ev_type_per_ob_type);
    let model_opt = invert_ob_type_map(&model_abs.optional_ev_type_per_ob_type);

    let (alphabet, object_types, total_activities) =
        build_pattern_universe(&log_rel, &model_rel, log_abs, model_abs);

    let (control_log, control_model) =
        build_control_patterns(log_abs, model_abs, &alphabet, &object_types);
    let (multiplicity_log, multiplicity_model) = build_multiplicity_patterns(
        [&log_rel, &log_div, &log_def, &log_con, &log_opt],
        [&model_rel, &model_div, &model_def, &model_con, &model_opt],
        &total_activities,
        &object_types,
    );

    let (identity_log, identity_model) = build_identity_patterns(
        &log_abs.ident,
        &model_abs.ident,
        &log_rel,
        &model_rel,
        &total_activities,
        &object_types,
    );

    let (control_fitness, control_precision) = category_scores(&control_log, &control_model);
    let (multiplicity_fitness, multiplicity_precision) =
        category_scores(&multiplicity_log, &multiplicity_model);
    let (identity_fitness, identity_precision) = category_scores(&identity_log, &identity_model);

    let overall_fitness = (control_fitness + multiplicity_fitness + identity_fitness) / 3.0;
    let overall_precision = (control_precision + multiplicity_precision + identity_precision) / 3.0;

    FootprintConformance {
        control_fitness,
        control_precision,
        multiplicity_fitness,
        multiplicity_precision,
        identity_fitness,
        identity_precision,
        overall_fitness,
        overall_precision,
    }
}

/// Computes footprint-based conformance between two OCPT process trees.
pub fn compute_footprint_conformance_ocpt_vs_ocpt(
    log_ocpt: &OCPT,
    model_ocpt: &OCPT,
) -> FootprintConformance {
    let log_abs = OCLanguageAbstraction::create_from_oc_process_tree(log_ocpt);
    let model_abs = OCLanguageAbstraction::create_from_oc_process_tree(model_ocpt);
    compute_footprint_conformance_abstractions(&log_abs, &model_abs)
}

fn category_scores(log_values: &[bool], model_values: &[bool]) -> (f64, f64) {
    let mut total_log = 0usize;
    let mut total_model = 0usize;
    let mut overlap = 0usize;

    for (log_v, model_v) in log_values.iter().zip(model_values.iter()) {
        if *log_v {
            total_log += 1;
        }
        if *model_v {
            total_model += 1;
        }
        if *log_v && *model_v {
            overlap += 1;
        }
    }

    let fitness = if total_log > 0 {
        overlap as f64 / total_log as f64
    } else {
        1.0
    };
    let precision = if total_model > 0 {
        overlap as f64 / total_model as f64
    } else {
        1.0
    };

    (fitness, precision)
}

fn build_pattern_universe(
    log_rel: &HashMap<EventType, HashSet<ObjectType>>,
    model_rel: &HashMap<EventType, HashSet<ObjectType>>,
    log_abs: &OCLanguageAbstraction,
    model_abs: &OCLanguageAbstraction,
) -> (Vec<EventType>, Vec<ObjectType>, Vec<EventType>) {
    let mut alphabet_set: HashSet<EventType> = log_rel.keys().cloned().collect();
    alphabet_set.extend(model_rel.keys().cloned());
    let mut alphabet: Vec<EventType> = alphabet_set.into_iter().collect();
    alphabet.sort();

    let mut object_type_set: HashSet<ObjectType> = log_abs
        .directly_follows_ev_types_per_ob_type
        .keys()
        .cloned()
        .collect();
    object_type_set.extend(
        model_abs
            .directly_follows_ev_types_per_ob_type
            .keys()
            .cloned(),
    );
    let mut object_types: Vec<ObjectType> = object_type_set.into_iter().collect();
    object_types.sort();

    // Multiplicity and identity patterns range over the set of activities of log and model
    // (BPM 2026 footprint, Sec. 3.2), so activities occurring in both are counted once.
    let total_activities = alphabet.clone();

    (alphabet, object_types, total_activities)
}

fn build_control_patterns(
    log_abs: &OCLanguageAbstraction,
    model_abs: &OCLanguageAbstraction,
    alphabet: &[EventType],
    object_types: &[ObjectType],
) -> (Vec<bool>, Vec<bool>) {
    let mut log_values = Vec::new();
    let mut model_values = Vec::new();

    for a in alphabet {
        for b in alphabet {
            for ot in object_types {
                let log_has = log_abs
                    .directly_follows_ev_types_per_ob_type
                    .get(ot)
                    .is_some_and(|set| set.contains(&(a.clone(), b.clone())));
                let model_has = model_abs
                    .directly_follows_ev_types_per_ob_type
                    .get(ot)
                    .is_some_and(|set| set.contains(&(a.clone(), b.clone())));
                log_values.push(log_has);
                model_values.push(model_has);
            }
        }
    }

    for a in alphabet {
        for ot in object_types {
            let log_has = log_abs
                .start_ev_type_per_ob_type
                .get(ot)
                .is_some_and(|set| set.contains(a));
            let model_has = model_abs
                .start_ev_type_per_ob_type
                .get(ot)
                .is_some_and(|set| set.contains(a));
            log_values.push(log_has);
            model_values.push(model_has);
        }
    }

    for a in alphabet {
        for ot in object_types {
            let log_has = log_abs
                .end_ev_type_per_ob_type
                .get(ot)
                .is_some_and(|set| set.contains(a));
            let model_has = model_abs
                .end_ev_type_per_ob_type
                .get(ot)
                .is_some_and(|set| set.contains(a));
            log_values.push(log_has);
            model_values.push(model_has);
        }
    }

    (log_values, model_values)
}

fn build_multiplicity_patterns(
    log_maps: [&MultiplicityMap; 5],
    model_maps: [&MultiplicityMap; 5],
    total_activities: &[EventType],
    object_types: &[ObjectType],
) -> (Vec<bool>, Vec<bool>) {
    // NOTE: The paper uses multiplicity patterns rel_ot>1, rel_ot<1, rel_a>1, rel_a<1.
    // The Python implementation instead uses related/divergent/deficient/convergent/optional
    // patterns from the abstractions. We mirror the Python behavior here.
    let mut log_values = Vec::new();
    let mut model_values = Vec::new();

    for a in total_activities {
        for ot in object_types {
            for (log_map, model_map) in log_maps.iter().zip(model_maps.iter()) {
                let log_has = log_map.get(a).is_some_and(|set| set.contains(ot));
                let model_has = model_map.get(a).is_some_and(|set| set.contains(ot));
                log_values.push(log_has);
                model_values.push(model_has);
            }
        }
    }

    (log_values, model_values)
}

fn build_identity_patterns(
    log_ident: &HashSet<IdentityPattern>,
    model_ident: &HashSet<IdentityPattern>,
    log_rel: &HashMap<EventType, HashSet<ObjectType>>,
    model_rel: &HashMap<EventType, HashSet<ObjectType>>,
    total_activities: &[EventType],
    object_types: &[ObjectType],
) -> (Vec<bool>, Vec<bool>) {
    let mut log_values = Vec::new();
    let mut model_values = Vec::new();

    for a in total_activities {
        for b in total_activities {
            // Patterns with a == b are intended: they cover identity across repeated `a`-events.
            for ot1 in object_types {
                for ot2 in object_types {
                    if ot1 == ot2 {
                        continue;
                    }

                    let rel_ok = related_in_any(a, b, ot1, ot2, log_rel, model_rel);
                    if !rel_ok {
                        continue;
                    }

                    let key = (ot1.clone(), ot2.clone(), a.clone(), b.clone());
                    // The log abstraction reports unsupported patterns among activities related to
                    // `ot1` or `ot2` in the log; report the remaining ones here.
                    let in_log = |act: &str| {
                        log_rel
                            .get(act)
                            .is_some_and(|set| set.contains(ot1) || set.contains(ot2))
                    };
                    if !(in_log(a) && in_log(b)) {
                        log_unsupported_identity_pattern(&key);
                    }
                    // A pattern absent from the log's identity patterns counts as a violation,
                    // also if it is vacuous in the log (e.g., `b` never occurs): the log does not
                    // support it and hence cannot confirm it.
                    log_values.push(!log_ident.contains(&key));
                    model_values.push(!model_ident.contains(&key));
                }
            }
        }
    }

    (log_values, model_values)
}

fn related_in_any(
    a: &str,
    b: &str,
    ot1: &str,
    ot2: &str,
    log_rel: &HashMap<EventType, HashSet<ObjectType>>,
    model_rel: &HashMap<EventType, HashSet<ObjectType>>,
) -> bool {
    let log_ok = log_rel
        .get(a)
        .is_some_and(|set| set.contains(ot1) && set.contains(ot2))
        && log_rel
            .get(b)
            .is_some_and(|set| set.contains(ot1) && set.contains(ot2));

    if log_ok {
        return true;
    }

    model_rel
        .get(a)
        .is_some_and(|set| set.contains(ot1) && set.contains(ot2))
        && model_rel
            .get(b)
            .is_some_and(|set| set.contains(ot1) && set.contains(ot2))
}
