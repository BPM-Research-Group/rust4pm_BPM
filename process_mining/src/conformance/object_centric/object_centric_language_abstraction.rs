//! Object-centric OCEL and OCPT Abstraction for Conformance Checking
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::ops::{AddAssign, DivAssign};
use uuid::Uuid;

use crate::core::event_data::object_centric::linked_ocel::index_linked_ocel::{
    EventIndex, ObjectIndex,
};
use crate::core::event_data::object_centric::linked_ocel::{IndexLinkedOCEL, LinkedOCELAccess};
use crate::core::process_models::object_centric::ocdfg::object_centric_dfg_struct::OCDirectlyFollowsGraph;
use crate::core::process_models::object_centric::ocpt::object_centric_process_tree_struct::{
    IdentityRelationKind, OCPTLeafLabel, OCPTNode, OCPTOperatorType, OCPT,
};
use crate::core::process_models::object_centric::ocpt::{EventType, ObjectType};

/// Identity implication pattern `(left_object_type, right_object_type, from_activity, to_activity)`.
pub type IdentityPattern = (ObjectType, ObjectType, EventType, EventType);

///
/// An object-centric language abstraction based on:
/// - the start event types,
/// - the end event types,
/// - the directly-follows event types,
/// - related event types,
/// - divergent event types,
/// - convergent event types,
/// - deficient event types,
/// - and optional event types per object type.
///
/// Conformance can be checked between two [`OCLanguageAbstraction`] in a footprint-based manner.
///
#[derive(Debug, Serialize, Deserialize, Default)]
pub struct OCLanguageAbstraction {
    /// The start event types per object type
    pub start_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>>,
    /// The end event types per object type
    pub end_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>>,
    /// The directly-following event types per object type
    pub directly_follows_ev_types_per_ob_type: HashMap<ObjectType, HashSet<(EventType, EventType)>>,
    /// The related event types per object type
    pub related_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>>,
    /// The divergent event types per object type
    pub divergent_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>>,
    /// The convergent event types per object type
    pub convergent_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>>,
    /// The deficient event types per object type
    pub deficient_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>>,
    /// The optional event types per object type
    pub optional_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>>,
    /// The identity implication patterns derived for footprint conformance
    #[serde(default)]
    pub ident: HashSet<IdentityPattern>,
}

impl OCLanguageAbstraction {
    ///
    /// Creates an [`OCLanguageAbstraction`] from an [`OCPT`]
    ///
    pub fn create_from_oc_process_tree(ocpt: &OCPT) -> Self {
        // Returns an empty abstraction if the tree is invalid
        if ocpt.is_valid() {
            let node_uuids = ocpt.find_all_node_uuids();

            match &ocpt.root {
                OCPTNode::Operator(op) => {
                    // Information is stored per node
                    let node_map: HashMap<Uuid, HashMap<&EventType, HashSet<&ObjectType>>> =
                        node_uuids
                            .iter()
                            .map(|&uuid| (*uuid, HashMap::new()))
                            .collect();

                    // Recursively compute relatedness
                    let mut related_ev_type_per_ob_type: HashMap<
                        Uuid,
                        HashMap<&EventType, HashSet<&ObjectType>>,
                    > = node_map.clone();
                    op.compute_related(&mut related_ev_type_per_ob_type);

                    // Recursively compute divergence
                    let mut divergent_ev_type_per_ob_type: HashMap<
                        Uuid,
                        HashMap<&EventType, HashSet<&ObjectType>>,
                    > = node_map.clone();
                    op.compute_div(
                        &mut divergent_ev_type_per_ob_type,
                        &related_ev_type_per_ob_type,
                    );

                    // Recursively compute leaf divergence
                    let mut leaf_div_ob_types_per_node: HashMap<
                        Uuid,
                        HashMap<&EventType, HashSet<&ObjectType>>,
                    > = node_map.clone();
                    op.compute_leaf_div(&mut leaf_div_ob_types_per_node);

                    // Recursively compute leaf convergence
                    let mut leaf_conv_ob_types_per_node: HashMap<
                        Uuid,
                        HashMap<&EventType, HashSet<&ObjectType>>,
                    > = node_map.clone();
                    op.compute_leaf_conv(&mut leaf_conv_ob_types_per_node);

                    // Recursively compute leaf deficiency
                    let mut leaf_def_ob_types_per_node: HashMap<
                        Uuid,
                        HashMap<&EventType, HashSet<&ObjectType>>,
                    > = node_map.clone();
                    op.compute_leaf_def(&mut leaf_def_ob_types_per_node);

                    // Recursively compute optionality, starting from the leaves' divergence
                    let mut optional_ev_type_per_ob_type: HashMap<
                        Uuid,
                        HashMap<&EventType, HashSet<&ObjectType>>,
                    > = node_map.clone();
                    ocpt.find_all_leaves().into_iter().for_each(|leaf| {
                        if let OCPTLeafLabel::Activity(leaf_label) = &leaf.activity_label {
                            optional_ev_type_per_ob_type
                                .entry(leaf.uuid)
                                .or_default()
                                .insert(leaf_label, leaf.divergent_ob_types.iter().collect());
                        }
                    });
                    op.compute_opt(
                        &mut optional_ev_type_per_ob_type,
                        &related_ev_type_per_ob_type,
                    );

                    // Extend convergence information
                    let convergent_ev_type_per_ob_type: HashMap<&EventType, HashSet<&ObjectType>> =
                        op.compute_conv(
                            related_ev_type_per_ob_type.get(&op.uuid).unwrap(),
                            optional_ev_type_per_ob_type.get(&op.uuid).unwrap(),
                            leaf_def_ob_types_per_node.get(&op.uuid).unwrap(),
                            divergent_ev_type_per_ob_type.get(&op.uuid).unwrap(),
                            leaf_conv_ob_types_per_node.get(&op.uuid).unwrap(),
                        );

                    // Extend deficiency information
                    let deficient_ev_type_per_ob_type: HashMap<&EventType, HashSet<&ObjectType>> =
                        op.compute_def(
                            related_ev_type_per_ob_type.get(&op.uuid).unwrap(),
                            optional_ev_type_per_ob_type.get(&op.uuid).unwrap(),
                            leaf_conv_ob_types_per_node.get(&op.uuid).unwrap(),
                            divergent_ev_type_per_ob_type.get(&op.uuid).unwrap(),
                            leaf_def_ob_types_per_node.get(&op.uuid).unwrap(),
                        );

                    // Compute directly-follows information
                    let dfg_per_ob_type = related_ev_type_per_ob_type
                        .get(&op.uuid)
                        .unwrap()
                        .values()
                        .flatten()
                        .collect::<HashSet<_>>()
                        .iter()
                        .map(|&&ob_type| {
                            (
                                ob_type,
                                op.get_directly_follows_relations(
                                    ob_type,
                                    &related_ev_type_per_ob_type,
                                    &leaf_div_ob_types_per_node,
                                ),
                            )
                        })
                        .collect::<HashMap<&ObjectType, (_, _, _, _)>>();

                    let mut start_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> =
                        HashMap::new();

                    let mut end_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> =
                        HashMap::new();

                    let mut directly_follows_ev_types_per_ob_type: HashMap<
                        ObjectType,
                        HashSet<(EventType, EventType)>,
                    > = HashMap::new();

                    // Extract directly-follows information
                    dfg_per_ob_type
                        .iter()
                        .for_each(|(&ob_type, (start_evs, end_evs, dfr, _))| {
                            start_ev_type_per_ob_type.insert(
                                ob_type.clone(),
                                start_evs
                                    .iter()
                                    .map(|&start_ev_type| start_ev_type.clone())
                                    .collect(),
                            );

                            end_ev_type_per_ob_type.insert(
                                ob_type.clone(),
                                end_evs
                                    .iter()
                                    .map(|&end_ev_type| end_ev_type.to_owned())
                                    .collect(),
                            );

                            directly_follows_ev_types_per_ob_type.insert(
                                ob_type.clone(),
                                dfr.iter()
                                    .map(|&(from, to)| (from.clone(), to.clone()))
                                    .collect(),
                            );
                        });

                    let related_ob_type_per_ev_type: HashMap<ObjectType, HashSet<EventType>> =
                        Self::unpack_root_ev_type_per_ob_type(
                            &op.uuid,
                            related_ev_type_per_ob_type,
                        );
                    let ob_types = compute_rel_ob_types(&related_ob_type_per_ev_type);

                    let mut abstraction = Self {
                        start_ev_type_per_ob_type,
                        end_ev_type_per_ob_type,
                        directly_follows_ev_types_per_ob_type,
                        related_ev_type_per_ob_type: change_ob_type_as_key(
                            related_ob_type_per_ev_type,
                            &ob_types,
                        ),
                        divergent_ev_type_per_ob_type: change_ob_type_as_key(
                            Self::unpack_root_ev_type_per_ob_type(
                                &op.uuid,
                                divergent_ev_type_per_ob_type,
                            ),
                            &ob_types,
                        ),
                        convergent_ev_type_per_ob_type: change_ob_type_as_key(
                            convergent_ev_type_per_ob_type
                                .iter()
                                .map(|(&ob_type, ev_types)| {
                                    (
                                        ob_type.clone(),
                                        ev_types.iter().map(|&ev_type| ev_type.clone()).collect(),
                                    )
                                })
                                .collect(),
                            &ob_types,
                        ),
                        deficient_ev_type_per_ob_type: change_ob_type_as_key(
                            deficient_ev_type_per_ob_type
                                .iter()
                                .map(|(&ob_type, ev_types)| {
                                    (
                                        ob_type.clone(),
                                        ev_types.iter().map(|&ev_type| ev_type.clone()).collect(),
                                    )
                                })
                                .collect(),
                            &ob_types,
                        ),
                        optional_ev_type_per_ob_type: change_ob_type_as_key(
                            Self::unpack_root_ev_type_per_ob_type(
                                &op.uuid,
                                optional_ev_type_per_ob_type,
                            ),
                            &ob_types,
                        ),
                        ident: HashSet::new(),
                    };
                    abstraction.ident = compute_model_identity_implications(
                        ocpt,
                        &invert_ob_type_map(&abstraction.related_ev_type_per_ob_type),
                    );
                    abstraction
                }

                OCPTNode::Leaf(leaf) => match &leaf.activity_label {
                    OCPTLeafLabel::Activity(label) => {
                        let (
                            start_ev_type_per_ob_type,
                            end_ev_type_per_ob_type,
                            directly_follows_ev_types_per_ob_type,
                            related_ev_type_per_ob_type,
                            divergent_ev_type_per_ob_type,
                            convergent_ev_type_per_ob_type,
                            deficient_ev_type_per_ob_type,
                            optional_ev_type_per_ob_type,
                        ) = leaf
                            .related_ob_types
                            .iter()
                            .map(|ob_type| {
                                let (start_evs, end_evs, dfr, _) =
                                    leaf.get_directly_follows_relations(ob_type);
                                (
                                    (ob_type.clone(), start_evs.into_iter().cloned().collect()),
                                    (ob_type.clone(), end_evs.into_iter().cloned().collect()),
                                    (
                                        ob_type.clone(),
                                        dfr.into_iter()
                                            .map(|(from, to)| (from.clone(), to.clone()))
                                            .collect(),
                                    ),
                                    (ob_type.clone(), HashSet::from([label.clone()])),
                                    (
                                        ob_type.clone(),
                                        if leaf.divergent_ob_types.contains(ob_type) {
                                            HashSet::from([label.clone()])
                                        } else {
                                            HashSet::new()
                                        },
                                    ),
                                    (
                                        ob_type.clone(),
                                        if leaf.convergent_ob_types.contains(ob_type) {
                                            HashSet::from([label.clone()])
                                        } else {
                                            HashSet::new()
                                        },
                                    ),
                                    (
                                        ob_type.clone(),
                                        if leaf.deficient_ob_types.contains(ob_type) {
                                            HashSet::from([label.clone()])
                                        } else {
                                            HashSet::new()
                                        },
                                    ),
                                    (
                                        ob_type.clone(),
                                        if leaf.divergent_ob_types.contains(ob_type) {
                                            HashSet::from([label.clone()])
                                        } else {
                                            HashSet::new()
                                        },
                                    ),
                                )
                            })
                            .multiunzip();

                        let mut abstraction = Self {
                            start_ev_type_per_ob_type,
                            end_ev_type_per_ob_type,
                            directly_follows_ev_types_per_ob_type,
                            related_ev_type_per_ob_type,
                            divergent_ev_type_per_ob_type,
                            convergent_ev_type_per_ob_type,
                            deficient_ev_type_per_ob_type,
                            optional_ev_type_per_ob_type,
                            ident: HashSet::new(),
                        };
                        abstraction.ident = compute_model_identity_implications(
                            ocpt,
                            &invert_ob_type_map(&abstraction.related_ev_type_per_ob_type),
                        );
                        abstraction
                    }
                    OCPTLeafLabel::Tau => Self::default(),
                },
            }
        } else {
            Self::default()
        }
    }

    ///
    /// For a given node ID clone the stored information
    ///
    pub fn unpack_root_ev_type_per_ob_type(
        root_uuid: &Uuid,
        ev_type_per_ob_type: HashMap<Uuid, HashMap<&ObjectType, HashSet<&EventType>>>,
    ) -> HashMap<ObjectType, HashSet<EventType>> {
        ev_type_per_ob_type
            .get(root_uuid)
            .unwrap()
            .iter()
            .map(|(&ob_type, ev_types)| {
                (ob_type.clone(), ev_types.iter().cloned().cloned().collect())
            })
            .collect()
    }

    ///
    /// Creates an abstraction from an [`OCEL`](crate::core::event_data::object_centric::OCEL).
    ///
    /// Multiplicity properties include every event and object in the input. In particular, events
    /// without E2O relations can witness deficiency and objects without E2O relations can witness
    /// optionality when the corresponding activity and object type are related elsewhere.
    /// For a related activity/type pair, convergence and deficiency respectively require an event
    /// with more than one or with zero objects of that type; divergence and optionality respectively
    /// require an object with more than one or with zero events of that activity.
    ///
    pub fn create_from_ocel(locel: &IndexLinkedOCEL) -> Self {
        let (abstraction, identity_evaluation) =
            Self::create_from_ocel_with_identity_evaluation(locel);
        identity_evaluation
            .unsupported
            .iter()
            .for_each(log_unsupported_identity_pattern);
        abstraction
    }

    fn create_from_ocel_with_identity_evaluation(
        locel: &IndexLinkedOCEL,
    ) -> (Self, LogIdentityEvaluation) {
        // Computes the directly-follows graphs for all object types
        let directly_follows_graph: OCDirectlyFollowsGraph<'_> =
            OCDirectlyFollowsGraph::create_from_ocel(locel);

        // Sets up the result hashmaps
        let mut start_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> = HashMap::new();
        let mut end_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> = HashMap::new();
        let mut directly_follows_ev_types_per_ob_type: HashMap<
            ObjectType,
            HashSet<(EventType, EventType)>,
        > = HashMap::new();
        let mut related_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> =
            HashMap::new();
        let mut divergent_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> =
            HashMap::new();
        let mut convergent_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> =
            HashMap::new();
        let mut deficient_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> =
            HashMap::new();
        let mut optional_ev_type_per_ob_type: HashMap<ObjectType, HashSet<EventType>> =
            HashMap::new();

        // Extracts the DFG information
        locel.get_ob_types().for_each(|ob_type| {
            let ev_type_dfg = directly_follows_graph
                .object_type_to_dfg
                .get(ob_type)
                .unwrap();

            start_ev_type_per_ob_type
                .insert(ob_type.to_string(), ev_type_dfg.start_activities.clone());
            end_ev_type_per_ob_type.insert(ob_type.to_string(), ev_type_dfg.end_activities.clone());

            let ev_type_directly_follows: HashSet<(String, String)> = ev_type_dfg
                .directly_follows_relations
                .keys()
                .map(|(from, to)| (from.to_string(), to.to_string()))
                .collect();
            directly_follows_ev_types_per_ob_type
                .insert(ob_type.to_string(), ev_type_directly_follows);

            let ev_types: HashSet<String> = locel
                .get_ev_types()
                .map(|event_type| event_type.to_string())
                .collect();

            related_ev_type_per_ob_type.insert(ob_type.to_string(), ev_types);
            divergent_ev_type_per_ob_type.insert(ob_type.to_string(), HashSet::new());
            convergent_ev_type_per_ob_type.insert(ob_type.to_string(), HashSet::new());
            deficient_ev_type_per_ob_type.insert(ob_type.to_string(), HashSet::new());
            optional_ev_type_per_ob_type.insert(ob_type.to_string(), HashSet::new());
        });

        locel.get_ev_types().for_each(|ev_type| {
            let ev_type_e2o_relations: HashSet<(&EventIndex, &ObjectIndex)> = locel
                .get_evs_of_type(ev_type)
                .flat_map(|ev_index| {
                    locel
                        .get_e2o(ev_index)
                        .map(move |(_, ob_index)| (ev_index, ob_index))
                })
                .collect();

            locel.get_ob_types().for_each(|ob_type| {
                let ob_type_e2o_relations: HashSet<(&EventIndex, &ObjectIndex)> = locel
                    .get_obs_of_type(ob_type)
                    .flat_map(|ob_index| {
                        locel
                            .get_e2o_rev(ob_index)
                            .map(move |(_, ev_index)| (ev_index, ob_index))
                    })
                    .collect::<HashSet<(&EventIndex, &ObjectIndex)>>();

                let ev_ob_type_e2o_relations: HashSet<&(&EventIndex, &ObjectIndex)> =
                    ob_type_e2o_relations
                        .intersection(&ev_type_e2o_relations)
                        .collect::<HashSet<_>>();

                let activity_event_count = locel.get_evs_of_type(ev_type).count();

                let related_activity_event_count = ev_ob_type_e2o_relations
                    .iter()
                    .map(|&(ev_index, _)| ev_index)
                    .collect::<HashSet<_>>()
                    .len();

                if related_activity_event_count == 0 {
                    related_ev_type_per_ob_type
                        .get_mut(ob_type)
                        .unwrap()
                        .remove(ev_type);
                } else if related_activity_event_count < activity_event_count {
                    deficient_ev_type_per_ob_type
                        .get_mut(ob_type)
                        .unwrap()
                        .insert(ev_type.to_string());
                }

                let num_of_obj_with_ob_type = locel.get_obs_of_type(ob_type).count();
                let num_of_obj_with_ob_and_ev_type = ev_ob_type_e2o_relations
                    .iter()
                    .map(|&&(_, ob_index)| ob_index)
                    .collect::<HashSet<_>>()
                    .len();

                if num_of_obj_with_ob_type > num_of_obj_with_ob_and_ev_type
                    && related_ev_type_per_ob_type
                        .get(ob_type)
                        .unwrap()
                        .contains(&ev_type.to_string())
                {
                    optional_ev_type_per_ob_type
                        .get_mut(ob_type)
                        .unwrap()
                        .insert(ev_type.to_string());
                }

                if Self::is_convergent_locel(locel, &ev_ob_type_e2o_relations, ob_type) {
                    convergent_ev_type_per_ob_type
                        .get_mut(ob_type)
                        .unwrap()
                        .insert(ev_type.to_string());
                }

                if Self::is_divergent_locel(locel, &ev_ob_type_e2o_relations, ob_type) {
                    divergent_ev_type_per_ob_type
                        .get_mut(ob_type)
                        .unwrap()
                        .insert(ev_type.to_string());
                }
            });
        });

        let mut abstraction = Self {
            start_ev_type_per_ob_type,
            end_ev_type_per_ob_type,
            directly_follows_ev_types_per_ob_type,
            related_ev_type_per_ob_type,
            divergent_ev_type_per_ob_type,
            convergent_ev_type_per_ob_type,
            deficient_ev_type_per_ob_type,
            optional_ev_type_per_ob_type,
            ident: HashSet::new(),
        };
        let identity_evaluation = compute_log_identity_evaluation(
            locel,
            &invert_ob_type_map(&abstraction.related_ev_type_per_ob_type),
        );
        abstraction.ident = identity_evaluation.satisfied.clone();
        (abstraction, identity_evaluation)
    }

    /// Creates an abstraction from a collection of independent OCEL cases.
    ///
    /// Each input is abstracted independently with [`Self::create_from_ocel`]. Start activities,
    /// end activities, directly-follows relations, convergence, and divergence are aggregated by
    /// set union. Relatedness, deficiency, and optionality are derived from multiplicities across
    /// the complete collection. Events and objects remain local to their input case; equal IDs in
    /// different cases denote different occurrences. Identity patterns must hold in every case
    /// where they are applicable.
    ///
    /// Returns [`Self::default`] when `locels` is empty.
    pub fn create_from_ocels<'a>(locels: impl IntoIterator<Item = &'a IndexLinkedOCEL>) -> Self {
        let mut result = Self::default();
        let mut applicable_identity_patterns = HashSet::new();
        let mut violated_identity_patterns = HashSet::new();
        let mut activity_event_counts: HashMap<EventType, usize> = HashMap::new();
        let mut related_activity_event_counts: HashMap<(EventType, ObjectType), usize> =
            HashMap::new();
        let mut object_counts: HashMap<ObjectType, usize> = HashMap::new();
        let mut participating_object_counts: HashMap<(EventType, ObjectType), usize> =
            HashMap::new();

        for locel in locels {
            let mut case_participating_objects: HashMap<
                (EventType, ObjectType),
                HashSet<ObjectIndex>,
            > = HashMap::new();

            for ev_index in locel.get_all_evs() {
                let ev_type = locel.get_ev_type_of(&ev_index).to_string();
                let mut related_ob_types = HashSet::new();

                // Object multiplicity is defined for every activity event, including events that
                // have no E2O relations at all.
                *activity_event_counts.entry(ev_type.clone()).or_default() += 1;

                for (_, ob_index) in locel.get_e2o(&ev_index) {
                    let ob_type = locel.get_ob_type_of(ob_index);
                    related_ob_types.insert(ob_type);
                    case_participating_objects
                        .entry((ev_type.clone(), ob_type.to_string()))
                        .or_default()
                        .insert(*ob_index);
                }

                // The set ensures that an event contributes at most once per object type,
                // independently of how many objects of that type it relates to.
                for ob_type in related_ob_types {
                    *related_activity_event_counts
                        .entry((ev_type.clone(), ob_type.to_string()))
                        .or_default() += 1;
                }
            }

            for (key, participating_objects) in case_participating_objects {
                *participating_object_counts.entry(key).or_default() += participating_objects.len();
            }

            for ob_type in locel.get_ob_types() {
                *object_counts.entry(ob_type.to_string()).or_default() +=
                    locel.get_obs_of_type(ob_type).count();
                result
                    .deficient_ev_type_per_ob_type
                    .entry(ob_type.to_string())
                    .or_default();
                result
                    .optional_ev_type_per_ob_type
                    .entry(ob_type.to_string())
                    .or_default();
                result
                    .related_ev_type_per_ob_type
                    .entry(ob_type.to_string())
                    .or_default();
            }

            let (case_abstraction, identity_evaluation) =
                Self::create_from_ocel_with_identity_evaluation(locel);

            applicable_identity_patterns.extend(identity_evaluation.applicable.iter().cloned());
            violated_identity_patterns.extend(
                identity_evaluation
                    .applicable
                    .difference(&identity_evaluation.satisfied)
                    .cloned(),
            );

            extend_map_sets(
                &mut result.start_ev_type_per_ob_type,
                case_abstraction.start_ev_type_per_ob_type,
            );
            extend_map_sets(
                &mut result.end_ev_type_per_ob_type,
                case_abstraction.end_ev_type_per_ob_type,
            );
            extend_map_sets(
                &mut result.directly_follows_ev_types_per_ob_type,
                case_abstraction.directly_follows_ev_types_per_ob_type,
            );
            extend_map_sets(
                &mut result.divergent_ev_type_per_ob_type,
                case_abstraction.divergent_ev_type_per_ob_type,
            );
            extend_map_sets(
                &mut result.convergent_ev_type_per_ob_type,
                case_abstraction.convergent_ev_type_per_ob_type,
            );
        }

        for ((ev_type, ob_type), related_activity_events) in &related_activity_event_counts {
            result
                .related_ev_type_per_ob_type
                .entry(ob_type.clone())
                .or_default()
                .insert(ev_type.clone());

            let total_activity_events = activity_event_counts[ev_type];
            if *related_activity_events > 0 && *related_activity_events < total_activity_events {
                result
                    .deficient_ev_type_per_ob_type
                    .entry(ob_type.clone())
                    .or_default()
                    .insert(ev_type.clone());
            }
        }

        for ((ev_type, ob_type), participating_objects) in participating_object_counts {
            let total_objects = object_counts[&ob_type];
            if participating_objects > 0 && participating_objects < total_objects {
                result
                    .optional_ev_type_per_ob_type
                    .entry(ob_type)
                    .or_default()
                    .insert(ev_type);
            }
        }

        // Consider all activity pairs of the collection, as a pair may not co-occur in any case
        let related = invert_ob_type_map(&result.related_ev_type_per_ob_type);
        for (ot1, ot2) in result
            .related_ev_type_per_ob_type
            .keys()
            .tuple_combinations()
            .flat_map(|(ot1, ot2)| [(ot1, ot2), (ot2, ot1)])
        {
            let activities = activities_for_type_pair(&related, ot1, ot2);
            for (a, b) in activities.iter().cartesian_product(&activities) {
                let pattern = (ot1.clone(), ot2.clone(), a.clone(), b.clone());
                if !applicable_identity_patterns.contains(&pattern) {
                    log_unsupported_identity_pattern(&pattern);
                }
                if !violated_identity_patterns.contains(&pattern) {
                    result.ident.insert(pattern);
                }
            }
        }
        result
    }

    ///
    /// Finds an object type to be convergent if there is an event that has an e2o relation to two
    /// objects with the same object type
    ///
    pub fn is_convergent_locel(
        locel: &IndexLinkedOCEL,
        ev_ob_type_e2o_relations: &HashSet<&(&EventIndex, &ObjectIndex)>,
        ob_type: &str,
    ) -> bool {
        let mut object_index_to_event_indices = HashSet::new();

        for &&(ev_index, ob_index) in ev_ob_type_e2o_relations {
            if locel.get_full_ob(ob_index).object_type.eq(ob_type) {
                if object_index_to_event_indices.contains(&ev_index) {
                    return true;
                }

                object_index_to_event_indices.insert(ev_index);
            }
        }
        false
    }

    ///
    /// An object type is checked to be divergent if an object of the given type is related to
    /// multiple events
    ///
    pub fn is_divergent_locel(
        _locel: &IndexLinkedOCEL,
        ev_ob_type_e2o_relations: &HashSet<&(&EventIndex, &ObjectIndex)>,
        _ob_type: &str,
    ) -> bool {
        let mut object_index_to_event_indices: HashMap<&ObjectIndex, HashSet<&EventIndex>> =
            HashMap::new();

        ev_ob_type_e2o_relations
            .iter()
            .for_each(|&&(ev_index, ob_index)| {
                object_index_to_event_indices
                    .entry(ob_index)
                    .or_insert_with(HashSet::new)
                    .insert(ev_index);
            });

        object_index_to_event_indices
            .values()
            .any(|ev_indices| ev_indices.len() > 1)
    }
}

fn extend_map_sets<K, V>(target: &mut HashMap<K, HashSet<V>>, source: HashMap<K, HashSet<V>>)
where
    K: Eq + Hash,
    V: Eq + Hash,
{
    for (key, values) in source {
        target.entry(key).or_default().extend(values);
    }
}

///
/// Reverses a `HashMap<EventType, HashSet<ObjectType>>` to `HashMap<ObjectType, HashSet<EventType>>`
/// and inserts missing object types given in `ob_types`
///
pub fn change_ob_type_as_key(
    ob_type_per_ev_type_mapping: HashMap<EventType, HashSet<ObjectType>>,
    ob_types: &HashSet<ObjectType>,
) -> HashMap<ObjectType, HashSet<EventType>> {
    let mut result: HashMap<ObjectType, HashSet<EventType>> = ob_types
        .iter()
        .map(|ob_type| (ob_type.clone(), HashSet::new()))
        .collect();

    ob_type_per_ev_type_mapping
        .iter()
        .for_each(|(ev_type, ob_types)| {
            ob_types.iter().for_each(|ob_type| {
                result
                    .entry(ob_type.clone())
                    .or_default()
                    .insert(ev_type.clone());
            })
        });

    result
}

///
/// Finds all object types that are related to at least one event type
///
pub fn compute_rel_ob_types(
    related_ob_type_per_ev_type: &HashMap<EventType, HashSet<ObjectType>>,
) -> HashSet<ObjectType> {
    related_ob_type_per_ev_type
        .values()
        .flat_map(|ob_types| ob_types.clone())
        .collect()
}

///
/// Reverses a `HashMap<ObjectType, HashSet<EventType>>` to
/// `HashMap<EventType, HashSet<ObjectType>>`.
///
pub fn invert_ob_type_map(
    map: &HashMap<ObjectType, HashSet<EventType>>,
) -> HashMap<EventType, HashSet<ObjectType>> {
    let mut result: HashMap<EventType, HashSet<ObjectType>> = HashMap::new();
    for (ob_type, ev_types) in map {
        for ev in ev_types {
            result
                .entry(ev.clone())
                .or_default()
                .insert(ob_type.clone());
        }
    }
    result
}

/// Computes the identity implication patterns for an OCEL abstraction.
pub fn compute_log_identity_implications(
    locel: &IndexLinkedOCEL,
    log_rel: &HashMap<EventType, HashSet<ObjectType>>,
) -> HashSet<IdentityPattern> {
    compute_log_identity_evaluation(locel, log_rel).satisfied
}

#[derive(Default)]
struct LogIdentityEvaluation {
    applicable: HashSet<IdentityPattern>,
    satisfied: HashSet<IdentityPattern>,
    unsupported: HashSet<IdentityPattern>,
}

/// Reports an identity pattern `(ot1, ot2, a, b)` that the log does not support. Without
/// evidence, there is no conflict: such a pattern does not count as violated.
pub(crate) fn log_unsupported_identity_pattern(pattern: &IdentityPattern) {
    let (ot1, ot2, a, b) = pattern;
    log::info!(
        "identity pattern {ot1} => {ot2} across ({a}, {b}) is not supported by the log; \
         not counted as violated"
    );
}

fn compute_log_identity_evaluation(
    locel: &IndexLinkedOCEL,
    log_rel: &HashMap<EventType, HashSet<ObjectType>>,
) -> LogIdentityEvaluation {
    let object_types: Vec<ObjectType> = locel.get_ob_types().map(|ot| ot.to_string()).collect();
    let mut events_by_type: HashMap<EventType, Vec<EventIndex>> = HashMap::new();
    for ev_type in locel.get_ev_types() {
        let evs = locel.get_evs_of_type(ev_type).cloned().collect::<Vec<_>>();
        events_by_type.insert(ev_type.to_string(), evs);
    }

    let mut result = LogIdentityEvaluation::default();

    for ot1 in &object_types {
        for ot2 in &object_types {
            if ot1 == ot2 {
                continue;
            }

            let activities = activities_for_type_pair(log_rel, ot1, ot2);
            for a in &activities {
                for b in &activities {
                    // Patterns with a == b are intended: they require an `ot1` object to carry
                    // the same `ot2` objects in all its `a`-events. Collecting the `a`-events
                    // twice then does not change the outcome.
                    let collect = |act: &EventType| {
                        events_by_type
                            .get(act)
                            .map(|events| collect_event_objects_for_types(locel, events, ot1, ot2))
                            .unwrap_or_default()
                    };
                    let a_subrelations = collect(a);
                    let b_subrelations = collect(b);

                    let pattern = (ot1.clone(), ot2.clone(), a.clone(), b.clone());
                    if !is_supported(locel, ot1, &a_subrelations, &b_subrelations) {
                        result.unsupported.insert(pattern.clone());
                        result.satisfied.insert(pattern);
                        continue;
                    }

                    let mut subrelations = a_subrelations;
                    subrelations.extend(b_subrelations);
                    result.applicable.insert(pattern.clone());
                    if check_implication(locel, ot1, &subrelations) {
                        result.satisfied.insert(pattern);
                    }
                }
            }
        }
    }

    result
}

/// Computes the identity implication patterns for an OCPT abstraction.
pub fn compute_model_identity_implications(
    ocpt: &OCPT,
    model_rel: &HashMap<EventType, HashSet<ObjectType>>,
) -> HashSet<IdentityPattern> {
    let mut raw: HashSet<IdentityPattern> = HashSet::new();
    collect_tree_identity_patterns(&ocpt.root, model_rel, &mut raw);
    close_identity_patterns(raw)
}

fn activities_for_type_pair(
    log_rel: &HashMap<EventType, HashSet<ObjectType>>,
    ot1: &str,
    ot2: &str,
) -> Vec<EventType> {
    let mut activities: Vec<EventType> = log_rel
        .iter()
        .filter_map(|(act, types)| {
            if types.contains(ot1) || types.contains(ot2) {
                Some(act.clone())
            } else {
                None
            }
        })
        .collect();
    activities.sort();
    activities
}

fn collect_event_objects_for_types(
    locel: &IndexLinkedOCEL,
    events: &[EventIndex],
    ot1: &str,
    ot2: &str,
) -> Vec<(EventIndex, Vec<ObjectIndex>)> {
    let mut result = Vec::new();
    for ev in events {
        let mut objs: Vec<ObjectIndex> = locel
            .get_e2o_set(ev)
            .iter()
            .filter(|ob| {
                let ob_type = locel.get_ob_type_of(*ob);
                ob_type == ot1 || ob_type == ot2
            })
            .copied()
            .collect();

        if objs.is_empty() {
            continue;
        }

        objs.sort_unstable_by_key(|ob| ob.into_inner());
        result.push((*ev, objs));
    }
    result
}

/// An identity pattern `(ot1, ot2, a, b)` is supported by a log iff some object of type `ot1`
/// occurs both in an `a`-event and in a `b`-event. A log that does not support a pattern cannot
/// show a conflict, so an unsupported pattern does not count as violated.
fn is_supported(
    locel: &IndexLinkedOCEL,
    ot1: &str,
    a_subrelations: &[(EventIndex, Vec<ObjectIndex>)],
    b_subrelations: &[(EventIndex, Vec<ObjectIndex>)],
) -> bool {
    let ot1_objects = |subrelations: &[(EventIndex, Vec<ObjectIndex>)]| {
        subrelations
            .iter()
            .flat_map(|(_ev, objs)| objs.iter().copied())
            .filter(|ob| locel.get_ob_type_of(ob) == ot1)
            .collect::<HashSet<ObjectIndex>>()
    };
    !ot1_objects(a_subrelations).is_disjoint(&ot1_objects(b_subrelations))
}

/// Checks the identity implication `ot1 => ot2` object-wise: it holds iff every object of type
/// `ot1` occurs, over all given events, together with exactly one distinct set of `ot1` and `ot2`
/// objects. This is stricter than the set-wise reading (equal `ot1`-sets imply equal `ot2`-sets,
/// BPM 2026 footprint, Def. 4), which also appears in the literature; the object-wise reading is
/// the intended one here.
///
/// Events without objects of `ot1` are not considered: the empty set is not a valid identity for
/// the implying type.
fn check_implication(
    locel: &IndexLinkedOCEL,
    ot1: &str,
    subrelations: &[(EventIndex, Vec<ObjectIndex>)],
) -> bool {
    let mut object_hashes: HashMap<ObjectIndex, HashSet<Vec<ObjectIndex>>> = HashMap::new();

    for (_ev, objs) in subrelations {
        for ob in objs {
            object_hashes.entry(*ob).or_default().insert(objs.clone());
        }
    }

    let mut max_ot1 = 0usize;
    for (ob, hashes) in &object_hashes {
        if locel.get_ob_type_of(ob) == ot1 {
            max_ot1 = max_ot1.max(hashes.len());
        }
    }

    max_ot1 == 1
}

fn collect_tree_identity_patterns(
    node: &OCPTNode,
    model_rel: &HashMap<EventType, HashSet<ObjectType>>,
    acc: &mut HashSet<IdentityPattern>,
) {
    match node {
        OCPTNode::Operator(op) => match &op.operator_type {
            OCPTOperatorType::IdentityRelation(rel) => {
                let child = op.children.first();
                if !matches!(
                    rel.kind,
                    IdentityRelationKind::Sync
                        | IdentityRelationKind::ImpConcurrent
                        | IdentityRelationKind::ImpOrdered
                ) {
                    if let Some(child) = child {
                        collect_tree_identity_patterns(child, model_rel, acc);
                    }
                    return;
                }

                let activities = child.map(collect_activities).unwrap_or_default();

                for a in &activities {
                    for b in &activities {
                        // Patterns with a == b are intended (identity within repeated `a`-events).
                        for left in &rel.left {
                            for right in &rel.right {
                                if !model_rel
                                    .get(a)
                                    .is_some_and(|set| set.contains(left) && set.contains(right))
                                {
                                    continue;
                                }
                                if !model_rel
                                    .get(b)
                                    .is_some_and(|set| set.contains(left) && set.contains(right))
                                {
                                    continue;
                                }

                                acc.insert((left.clone(), right.clone(), a.clone(), b.clone()));
                                if rel.kind.is_symmetric() {
                                    acc.insert((right.clone(), left.clone(), a.clone(), b.clone()));
                                }
                            }
                        }
                    }
                }

                if let Some(child) = child {
                    collect_tree_identity_patterns(child, model_rel, acc);
                }
            }
            _ => {
                for child in &op.children {
                    collect_tree_identity_patterns(child, model_rel, acc);
                }
            }
        },
        OCPTNode::Leaf(_) => {}
    }
}

fn collect_activities(node: &OCPTNode) -> HashSet<EventType> {
    let mut result = HashSet::new();
    match node {
        OCPTNode::Operator(op) => {
            for child in &op.children {
                result.extend(collect_activities(child));
            }
        }
        OCPTNode::Leaf(leaf) => {
            if let crate::core::process_models::object_centric::ocpt::object_centric_process_tree_struct::OCPTLeafLabel::Activity(label) =
                &leaf.activity_label
            {
                result.insert(label.clone());
            }
        }
    }
    result
}

fn close_identity_patterns(raw: HashSet<IdentityPattern>) -> HashSet<IdentityPattern> {
    let mut by_activity: HashMap<(EventType, EventType), HashSet<(ObjectType, ObjectType)>> =
        HashMap::new();

    for (ot1, ot2, a, b) in raw {
        by_activity.entry((a, b)).or_default().insert((ot1, ot2));
    }

    let mut result: HashSet<IdentityPattern> = HashSet::new();
    for ((a, b), edges) in by_activity {
        let closure = transitive_closure(edges);
        for (ot1, ot2) in closure {
            result.insert((ot1, ot2, a.clone(), b.clone()));
        }
    }

    result
}

fn transitive_closure(
    edges: HashSet<(ObjectType, ObjectType)>,
) -> HashSet<(ObjectType, ObjectType)> {
    let mut adj: HashMap<ObjectType, HashSet<ObjectType>> = HashMap::new();
    let mut nodes: HashSet<ObjectType> = HashSet::new();
    for (from, to) in &edges {
        adj.entry(from.clone()).or_default().insert(to.clone());
        nodes.insert(from.clone());
        nodes.insert(to.clone());
    }

    let mut closure: HashSet<(ObjectType, ObjectType)> = HashSet::new();
    for start in &nodes {
        let mut stack = Vec::new();
        let mut seen: HashSet<ObjectType> = HashSet::new();
        if let Some(nexts) = adj.get(start) {
            stack.extend(nexts.iter().cloned());
        }
        while let Some(curr) = stack.pop() {
            if !seen.insert(curr.clone()) {
                continue;
            }
            closure.insert((start.clone(), curr.clone()));
            if let Some(nexts) = adj.get(&curr) {
                for next in nexts {
                    if !seen.contains(next) {
                        stack.push(next.clone());
                    }
                }
            }
        }
    }
    closure
}

///
/// Computes fitness and precision by comparing the abstractions in a footprint-based manner,
/// weighting the conformance of directly-follows relations and all other properties equally
///
pub fn compute_fitness_precision(
    log_abstraction: &OCLanguageAbstraction,
    model_abstraction: &OCLanguageAbstraction,
) -> (f64, f64) {
    let all_ob_types = log_abstraction
        .related_ev_type_per_ob_type
        .keys()
        .collect::<HashSet<_>>()
        .union(
            &model_abstraction
                .related_ev_type_per_ob_type
                .keys()
                .collect::<HashSet<_>>(),
        )
        .cloned()
        .collect::<HashSet<_>>();

    let all_ev_types: HashSet<&EventType> = log_abstraction
        .directly_follows_ev_types_per_ob_type
        .values()
        .flat_map(|dfr| {
            let mut dfr_ev_types: HashSet<&EventType> = HashSet::new();

            dfr.iter().for_each(|(from, to)| {
                dfr_ev_types.insert(from);
                dfr_ev_types.insert(to);
            });

            dfr_ev_types
        })
        .collect::<HashSet<_>>();
    #[allow(clippy::type_complexity)]
    let pattern: Vec<(
        &HashMap<ObjectType, HashSet<EventType>>,
        &HashMap<ObjectType, HashSet<EventType>>,
    )> = vec![
        (
            &log_abstraction.start_ev_type_per_ob_type,
            &model_abstraction.start_ev_type_per_ob_type,
        ),
        (
            &log_abstraction.end_ev_type_per_ob_type,
            &model_abstraction.end_ev_type_per_ob_type,
        ),
        (
            &log_abstraction.related_ev_type_per_ob_type,
            &model_abstraction.related_ev_type_per_ob_type,
        ),
        (
            &log_abstraction.divergent_ev_type_per_ob_type,
            &model_abstraction.divergent_ev_type_per_ob_type,
        ),
        (
            &log_abstraction.convergent_ev_type_per_ob_type,
            &model_abstraction.convergent_ev_type_per_ob_type,
        ),
        (
            &log_abstraction.deficient_ev_type_per_ob_type,
            &model_abstraction.deficient_ev_type_per_ob_type,
        ),
        (
            &log_abstraction.optional_ev_type_per_ob_type,
            &model_abstraction.optional_ev_type_per_ob_type,
        ),
    ];

    let mut fit_per_ev_type = all_ev_types
        .iter()
        .map(|&ev_type| (ev_type, 0.0))
        .collect::<HashMap<_, _>>();
    let mut prec_per_ev_type = fit_per_ev_type.clone();
    let mut valid_fit_ev_type_count: usize = 0;
    let mut valid_prec_ev_type_count: usize = 0;

    all_ev_types.iter().for_each(|&ev_type| {
        let mut fit_pattern_matching: usize = 0;
        let mut prec_pattern_matching: usize = 0;

        pattern
            .iter()
            .for_each(|&(log_ev_type_per_ob_type, model_ev_type_per_ob_type)| {
                let mut matches_log = 0;
                let mut matches_model = 0;
                let mut matches_log_model = 0;

                all_ob_types.iter().for_each(|&ob_type| {
                    let in_log: bool = log_ev_type_per_ob_type
                        .get(ob_type)
                        .is_some_and(|set| set.contains(ev_type));
                    let in_model: bool = model_ev_type_per_ob_type
                        .get(ob_type)
                        .is_some_and(|set| set.contains(ev_type));

                    if in_log && in_model {
                        matches_log += 1;
                        matches_model += 1;
                        matches_log_model += 1;
                    } else if in_log {
                        matches_log += 1;
                    } else if in_model {
                        matches_model += 1;
                    }
                });

                if matches_log != 0 {
                    fit_per_ev_type
                        .get_mut(ev_type)
                        .unwrap()
                        .add_assign(matches_log_model as f64 / matches_log as f64);
                    fit_pattern_matching += 1;
                }

                if matches_model != 0 {
                    prec_per_ev_type
                        .get_mut(ev_type)
                        .unwrap()
                        .add_assign(matches_log_model as f64 / matches_model as f64);
                    prec_pattern_matching += 1;
                }
            });

        if fit_pattern_matching > 0 {
            fit_per_ev_type
                .get_mut(ev_type)
                .unwrap()
                .div_assign(fit_pattern_matching as f64);
            valid_fit_ev_type_count += 1;
        }
        if prec_pattern_matching > 0 {
            prec_per_ev_type
                .get_mut(ev_type)
                .unwrap()
                .div_assign(prec_pattern_matching as f64);
            valid_prec_ev_type_count += 1;
        }
    });

    let mut fit_per_dfr = all_ev_types
        .iter()
        .flat_map(|&from| {
            all_ev_types
                .iter()
                .map(|&to| ((from, to), 0.0))
                .collect::<HashMap<_, _>>()
        })
        .collect::<HashMap<_, _>>();
    let mut prec_per_dfr = fit_per_dfr.clone();

    let mut dfr_matches_fit = 0.0;
    let mut dfr_matches_prec = 0.0;
    all_ev_types.iter().for_each(|&from| {
        all_ev_types.iter().for_each(|&to| {
            let mut matches_log = 0.0;
            let mut matches_model = 0.0;
            let mut matches_log_model = 0.0;

            all_ob_types.iter().for_each(|&ob_type| {
                let in_log: bool = log_abstraction
                    .directly_follows_ev_types_per_ob_type
                    .get(ob_type)
                    .unwrap_or(&HashSet::new())
                    .contains(&(from.to_string(), to.to_string()));
                let in_model: bool = model_abstraction
                    .directly_follows_ev_types_per_ob_type
                    .get(ob_type)
                    .unwrap_or(&HashSet::new())
                    .contains(&(from.to_string(), to.to_string()));

                if in_log && in_model {
                    matches_log += 1.0;
                    matches_model += 1.0;
                    matches_log_model += 1.0;
                } else if in_log {
                    matches_log += 1.0;
                } else if in_model {
                    matches_model += 1.0;
                }
            });

            if matches_log != 0.0 {
                fit_per_dfr
                    .get_mut(&(from, to))
                    .unwrap()
                    .add_assign(matches_log_model / matches_log);
                dfr_matches_fit += 1.0;
            }
            if matches_model != 0.0 {
                prec_per_dfr
                    .get_mut(&(from, to))
                    .unwrap()
                    .add_assign(matches_log_model / matches_model);
                dfr_matches_prec += 1.0;
            }
        })
    });

    let mut fitness_weighted_ev_types = 0.0;
    fit_per_ev_type.iter().for_each(|(_, fit)| {
        fitness_weighted_ev_types += fit;
    });
    if valid_fit_ev_type_count > 0 {
        fitness_weighted_ev_types /= valid_fit_ev_type_count as f64;
    }
    let mut fitness_weighted_dfr = 0.0;
    fit_per_dfr.iter().for_each(|(_, fit)| {
        fitness_weighted_dfr += fit;
    });
    if dfr_matches_fit > 0.0 {
        fitness_weighted_dfr /= dfr_matches_fit;
    }

    let mut precision_weighted_ev_types = 0.0;
    prec_per_ev_type.iter().for_each(|(_, prec)| {
        precision_weighted_ev_types += prec;
    });
    if valid_prec_ev_type_count > 0 {
        precision_weighted_ev_types /= valid_prec_ev_type_count as f64;
    }

    let mut precision_weighted_dfr = 0.0;
    prec_per_dfr.iter().for_each(|(_, prec)| {
        precision_weighted_dfr += prec;
    });
    if dfr_matches_prec > 0.0 {
        precision_weighted_dfr /= dfr_matches_prec;
    }
    (
        (fitness_weighted_ev_types + fitness_weighted_dfr) / 2.0,
        (precision_weighted_ev_types + precision_weighted_dfr) / 2.0,
    )
}

#[cfg(test)]
mod tests {
    use std::{fs::File, time::Instant};

    use crate::{
        conformance::object_centric::{
            footprint_based_ocpt::{
                compute_footprint_conformance, compute_footprint_conformance_abstractions,
            },
            object_centric_language_abstraction::{
                compute_fitness_precision, OCLanguageAbstraction,
            },
        },
        core::{
            event_data::object_centric::linked_ocel::IndexLinkedOCEL,
            process_models::object_centric::ocpt::object_centric_process_tree_struct::{
                IdentityRelation, IdentityRelationKind, OCPTNode, OCPTOperatorType, OCPT,
            },
            OCEL,
        },
        ocel,
        test_utils::get_test_data_path,
        Importable,
    };

    fn create_test_tree() -> OCPT {
        let mut root_op = OCPTNode::new_operator(OCPTOperatorType::Sequence);

        let mut place: OCPTNode = OCPTNode::new_leaf(Some("place".to_string()));
        place.add_convergent_ob_type(&"i".to_string());
        place.add_divergent_ob_type(&"c".to_string());
        place.add_related_ob_type(&"c".to_string());
        place.add_related_ob_type(&"o".to_string());
        place.add_related_ob_type(&"i".to_string());
        root_op.add_child(place);

        let mut pay_pack_operator = OCPTNode::new_operator(OCPTOperatorType::Concurrency);

        let mut pay: OCPTNode = OCPTNode::new_leaf(Some("pay".to_string()));
        pay.add_convergent_ob_type(&"i".to_string());
        pay.add_divergent_ob_type(&"c".to_string());
        pay.add_related_ob_type(&"c".to_string());
        pay.add_related_ob_type(&"o".to_string());
        pay.add_related_ob_type(&"i".to_string());
        pay_pack_operator.add_child(pay);

        let mut pack: OCPTNode = OCPTNode::new_leaf(Some("pack".to_string()));
        pack.add_convergent_ob_type(&"i".to_string());
        pack.add_divergent_ob_type(&"o".to_string());
        pack.add_divergent_ob_type(&"e".to_string());
        pack.add_related_ob_type(&"o".to_string());
        pack.add_related_ob_type(&"i".to_string());
        pack.add_related_ob_type(&"e".to_string());
        pay_pack_operator.add_child(pack);

        root_op.add_child(pay_pack_operator);

        let mut refund_pickup_operator = OCPTNode::new_operator(OCPTOperatorType::ExclusiveChoice);

        let mut refund: OCPTNode = OCPTNode::new_leaf(Some("refund".to_string()));
        refund.add_convergent_ob_type(&"i".to_string());
        refund.add_divergent_ob_type(&"o".to_string());
        refund.add_divergent_ob_type(&"e".to_string());
        refund.add_related_ob_type(&"o".to_string());
        refund.add_related_ob_type(&"i".to_string());
        refund.add_related_ob_type(&"e".to_string());
        refund_pickup_operator.add_child(refund);

        let mut pickup: OCPTNode = OCPTNode::new_leaf(Some("pickup".to_string()));
        pickup.add_convergent_ob_type(&"i".to_string());
        pickup.add_deficient_ob_type(&"e".to_string());
        pickup.add_divergent_ob_type(&"c".to_string());
        pickup.add_divergent_ob_type(&"e".to_string());
        pickup.add_related_ob_type(&"c".to_string());
        pickup.add_related_ob_type(&"o".to_string());
        pickup.add_related_ob_type(&"i".to_string());
        pickup.add_related_ob_type(&"e".to_string());
        refund_pickup_operator.add_child(pickup);

        root_op.add_child(refund_pickup_operator);

        OCPT::new(root_op)
    }

    fn create_test_ocel() -> OCEL {
        ocel!(
            events:
            ("place", ["c:1", "o:1", "i:1", "i:2"]),
            ("pack", ["o:1", "i:2", "e:1"]),
            ("place", ["c:1", "o:2", "i:3", "i:4"]),
            ("pay", ["c:1", "o:1", "i:1", "i:2"]),
            ("pickup", ["c:1", "o:1", "i:2", "e:1"]),
            ("pay", ["c:1", "o:2", "i:3", "i:4"]),
            ("pack", ["o:1", "o:2", "i:1", "i:3", "e:1"]),
            ("place", ["c:1", "o:3", "i:5"]),
            ("pack", ["o:2", "i:4", "e:1", "e:2"]),
            ("pickup", ["c:1", "o:2", "i:4", "e:1"]),
            ("pay", ["c:1", "o:3", "i:5"]),
            ("pack", ["o:3", "i:5", "e:1"]),
            ("pickup", ["c:1", "o:1", "o:2", "i:1", "i:3"]),
            ("refund", ["o:3", "i:5", "e:1"]),
            o2o:
        )
    }

    fn create_identity_test_tree() -> OCPT {
        let identity_rel = IdentityRelation {
            left: vec!["o".to_string()],
            right: vec!["i".to_string()],
            kind: IdentityRelationKind::Sync,
        };
        let mut root = OCPTNode::new_operator(OCPTOperatorType::IdentityRelation(identity_rel));

        let mut sequence = OCPTNode::new_operator(OCPTOperatorType::Sequence);
        let mut first = OCPTNode::new_leaf(Some("a".to_string()));
        first.add_related_ob_type(&"o".to_string());
        first.add_related_ob_type(&"i".to_string());
        let mut second = OCPTNode::new_leaf(Some("b".to_string()));
        second.add_related_ob_type(&"o".to_string());
        second.add_related_ob_type(&"i".to_string());
        sequence.add_child(first);
        sequence.add_child(second);
        root.add_child(sequence);

        OCPT::new(root)
    }

    fn linked(ocel: OCEL) -> IndexLinkedOCEL {
        IndexLinkedOCEL::from_ocel(ocel)
    }

    fn identity_pattern() -> (String, String, String, String) {
        (
            "o".to_string(),
            "i".to_string(),
            "a".to_string(),
            "b".to_string(),
        )
    }

    #[test]
    fn test_collection_unions_start_end_and_directly_follows() {
        let first = linked(ocel!(
            events:
            ("a", ["o:1"]),
            ("b", ["o:1"]),
            o2o:
        ));
        let second = linked(ocel!(
            events:
            ("c", ["o:1"]),
            ("d", ["o:1"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&first, &second]);

        assert_eq!(
            abstraction.start_ev_type_per_ob_type["o"],
            ["a".to_string(), "c".to_string()].into_iter().collect()
        );
        assert_eq!(
            abstraction.end_ev_type_per_ob_type["o"],
            ["b".to_string(), "d".to_string()].into_iter().collect()
        );
        assert_eq!(
            abstraction.directly_follows_ev_types_per_ob_type["o"],
            [
                ("a".to_string(), "b".to_string()),
                ("c".to_string(), "d".to_string()),
            ]
            .into_iter()
            .collect()
        );
    }

    #[test]
    fn test_collection_unions_relatedness_convergence_and_divergence() {
        let convergent = linked(ocel!(
            events:
            ("converge", ["o:1", "i:1", "i:2"]),
            o2o:
        ));
        let divergent = linked(ocel!(
            events:
            ("diverge", ["o:1", "i:1"]),
            ("diverge", ["o:1", "i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&convergent, &divergent]);

        assert_eq!(
            abstraction.related_ev_type_per_ob_type["i"],
            ["converge".to_string(), "diverge".to_string()]
                .into_iter()
                .collect()
        );
        assert!(abstraction.convergent_ev_type_per_ob_type["i"].contains("converge"));
        assert!(abstraction.divergent_ev_type_per_ob_type["o"].contains("diverge"));
    }

    #[test]
    fn test_collection_cross_case_variability_creates_global_deficiency() {
        let with_item = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            o2o:
        ));
        let without_item = linked(ocel!(
            events:
            ("pack", ["o:1"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&with_item, &without_item]);

        assert!(abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
        assert!(abstraction.deficient_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_all_occurrences_related_across_cases_are_not_deficient() {
        let first = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            o2o:
        ));
        let second = linked(ocel!(
            events:
            ("pack", ["o:2", "i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&first, &second]);

        assert!(abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.deficient_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_unrelated_pair_has_no_multiplicity_properties() {
        let first = linked(ocel!(
            events:
            ("pack", ["o:1"]),
            ("register", ["i:1"]),
            o2o:
        ));
        let second = linked(ocel!(
            events:
            ("pack", ["o:2"]),
            ("register", ["i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&first, &second]);

        assert!(!abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.convergent_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.divergent_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.deficient_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_multiple_same_type_objects_count_event_once() {
        let with_two_items = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1", "i:2"]),
            o2o:
        ));
        let without_item = linked(ocel!(
            events:
            ("pack", ["o:2"]),
            o2o:
        ));

        let abstraction =
            OCLanguageAbstraction::create_from_ocels([&with_two_items, &without_item]);

        assert!(abstraction.deficient_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_event_without_e2o_witnesses_deficiency() {
        let mut ocel = ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            ("pack", ["o:1", "i:1"]),
            o2o:
        );
        ocel.events[1].relationships.clear();
        let case = linked(ocel);

        let single = OCLanguageAbstraction::create_from_ocel(&case);
        let collection = OCLanguageAbstraction::create_from_ocels([&case]);

        assert!(single.deficient_ev_type_per_ob_type["i"].contains("pack"));
        assert!(collection.deficient_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_single_ocel_activity_without_e2o_is_not_spuriously_related() {
        let mut ocel = ocel!(
            events:
            ("pack", ["i:1"]),
            ("register", ["i:1"]),
            o2o:
        );
        ocel.events
            .iter_mut()
            .find(|event| event.event_type == "pack")
            .unwrap()
            .relationships
            .clear();
        let case = linked(ocel);

        let single = OCLanguageAbstraction::create_from_ocel(&case);
        let collection = OCLanguageAbstraction::create_from_ocels([&case]);

        for abstraction in [&single, &collection] {
            assert!(!abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
            assert!(!abstraction.deficient_ev_type_per_ob_type["i"].contains("pack"));
            assert!(!abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
        }
    }

    #[test]
    fn test_single_ocel_duplicate_edges_do_not_create_convergence() {
        let case = linked(ocel!(
            events:
            ("pack", ["i:1", "i:1"]),
            ("register", ["i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocel(&case);

        assert!(abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.convergent_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.divergent_ev_type_per_ob_type["i"].contains("pack"));
        assert!(abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_single_ocel_identical_context_repeated_activity_is_divergent() {
        let case = linked(ocel!(
            events:
            ("pack", ["i:1", "o:1"]),
            ("pack", ["i:1", "o:1"]),
            o2o:
        ));

        let single = OCLanguageAbstraction::create_from_ocel(&case);
        let collection = OCLanguageAbstraction::create_from_ocels([&case]);

        for abstraction in [&single, &collection] {
            assert!(abstraction.divergent_ev_type_per_ob_type["i"].contains("pack"));
            assert!(abstraction.divergent_ev_type_per_ob_type["o"].contains("pack"));
        }
    }

    #[test]
    fn test_single_ocel_separate_objects_participating_once_are_not_divergent() {
        let case = linked(ocel!(
            events:
            ("pack", ["i:1"]),
            ("pack", ["i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocel(&case);

        assert!(!abstraction.divergent_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_single_ocel_orphan_object_witnesses_optionality() {
        let mut ocel = ocel!(
            events:
            ("pack", ["i:1"]),
            ("register", ["i:2"]),
            o2o:
        );
        ocel.events
            .iter_mut()
            .find(|event| event.event_type == "register")
            .unwrap()
            .relationships
            .clear();
        let case = linked(ocel);

        let single = OCLanguageAbstraction::create_from_ocel(&case);
        let collection = OCLanguageAbstraction::create_from_ocels([&case]);

        for abstraction in [&single, &collection] {
            assert!(abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
            assert!(abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
        }
    }

    #[test]
    fn test_single_ocel_matches_one_element_collection_multiplicities() {
        let case = linked(ocel!(
            events:
            ("pack", ["i:1", "i:2", "o:1"]),
            ("pack", ["i:1", "o:1"]),
            ("ship", ["i:1"]),
            ("ship", ["o:1"]),
            o2o:
        ));

        let single = OCLanguageAbstraction::create_from_ocel(&case);
        let collection = OCLanguageAbstraction::create_from_ocels([&case]);

        assert_eq!(
            single.related_ev_type_per_ob_type,
            collection.related_ev_type_per_ob_type
        );
        assert_eq!(
            single.convergent_ev_type_per_ob_type,
            collection.convergent_ev_type_per_ob_type
        );
        assert_eq!(
            single.deficient_ev_type_per_ob_type,
            collection.deficient_ev_type_per_ob_type
        );
        assert_eq!(
            single.divergent_ev_type_per_ob_type,
            collection.divergent_ev_type_per_ob_type
        );
        assert_eq!(
            single.optional_ev_type_per_ob_type,
            collection.optional_ev_type_per_ob_type
        );
    }

    #[test]
    fn test_collection_within_case_variability_creates_deficiency() {
        let deficient = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            ("pack", ["o:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&deficient]);

        assert!(abstraction.deficient_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_cross_case_variability_creates_global_optionality() {
        let packing = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            o2o:
        ));
        let storing = linked(ocel!(
            events:
            ("store", ["i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&packing, &storing]);

        assert!(abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
        assert!(abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_all_objects_participating_across_cases_are_not_optional() {
        let first = linked(ocel!(
            events:
            ("pack", ["i:1"]),
            o2o:
        ));
        let second = linked(ocel!(
            events:
            ("pack", ["i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&first, &second]);

        assert!(abstraction.related_ev_type_per_ob_type["i"].contains("pack"));
        assert!(!abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_object_participating_in_multiple_events_counts_once() {
        let repeated_participation = linked(ocel!(
            events:
            ("pack", ["i:1"]),
            ("pack", ["i:1"]),
            ("store", ["i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&repeated_participation]);

        assert!(abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_within_case_optionality_is_retained() {
        let optional = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            ("register", ["i:2"]),
            o2o:
        ));
        let other = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&optional, &other]);

        assert!(abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_identity_pattern_in_all_applicable_cases_is_retained() {
        let first = linked(ocel!(
            events:
            ("a", ["o:1", "i:1"]),
            ("b", ["o:1", "i:1"]),
            o2o:
        ));
        let second = linked(ocel!(
            events:
            ("a", ["o:2", "i:2"]),
            ("b", ["o:2", "i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&first, &second]);

        assert!(abstraction.ident.contains(&identity_pattern()));
    }

    #[test]
    fn test_collection_identity_violation_in_applicable_case_removes_pattern() {
        let holding = linked(ocel!(
            events:
            ("a", ["o:1", "i:1"]),
            ("b", ["o:1", "i:1"]),
            o2o:
        ));
        let violating = linked(ocel!(
            events:
            ("a", ["o:1", "i:1"]),
            ("b", ["o:1", "i:2"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&holding, &violating]);

        assert!(!abstraction.ident.contains(&identity_pattern()));
    }

    #[test]
    fn test_collection_non_applicable_case_does_not_remove_identity_pattern() {
        let applicable = linked(ocel!(
            events:
            ("a", ["o:1", "i:1"]),
            ("b", ["o:1", "i:1"]),
            o2o:
        ));
        let non_applicable = linked(ocel!(
            events:
            ("a", ["o:1"]),
            ("b", ["o:1"]),
            o2o:
        ));

        let abstraction = OCLanguageAbstraction::create_from_ocels([&applicable, &non_applicable]);

        assert!(abstraction.ident.contains(&identity_pattern()));
    }

    #[test]
    fn test_collection_reused_local_event_and_object_ids_do_not_collide() {
        let first = linked(ocel!(
            events:
            ("pack", ["o:1", "i:1"]),
            o2o:
        ));
        let second = linked(ocel!(
            events:
            ("pack", ["o:1"]),
            ("register", ["i:1"]),
            o2o:
        ));
        assert_eq!(
            first.get_ocel_ref().events[0].id,
            second.get_ocel_ref().events[0].id
        );
        assert!(first.get_ob_index("o:1").is_some() && second.get_ob_index("o:1").is_some());
        assert!(first.get_ob_index("i:1").is_some() && second.get_ob_index("i:1").is_some());

        let abstraction = OCLanguageAbstraction::create_from_ocels([&first, &second]);

        assert!(abstraction.deficient_ev_type_per_ob_type["i"].contains("pack"));
        assert!(abstraction.optional_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_reused_local_ids_do_not_create_divergence() {
        let first = linked(ocel!(
            events:
            ("pack", ["i:1"]),
            o2o:
        ));
        let second = linked(ocel!(
            events:
            ("pack", ["i:1"]),
            o2o:
        ));
        assert_eq!(
            first.get_ocel_ref().events[0].id,
            second.get_ocel_ref().events[0].id
        );
        assert!(first.get_ob_index("i:1").is_some() && second.get_ob_index("i:1").is_some());

        let abstraction = OCLanguageAbstraction::create_from_ocels([&first, &second]);

        assert!(!abstraction.divergent_ev_type_per_ob_type["i"].contains("pack"));
    }

    #[test]
    fn test_collection_empty_input_returns_default_abstraction() {
        let abstraction = OCLanguageAbstraction::create_from_ocels(std::iter::empty());

        assert!(abstraction.start_ev_type_per_ob_type.is_empty());
        assert!(abstraction.end_ev_type_per_ob_type.is_empty());
        assert!(abstraction.directly_follows_ev_types_per_ob_type.is_empty());
        assert!(abstraction.related_ev_type_per_ob_type.is_empty());
        assert!(abstraction.divergent_ev_type_per_ob_type.is_empty());
        assert!(abstraction.convergent_ev_type_per_ob_type.is_empty());
        assert!(abstraction.deficient_ev_type_per_ob_type.is_empty());
        assert!(abstraction.optional_ev_type_per_ob_type.is_empty());
        assert!(abstraction.ident.is_empty());
    }

    #[test]
    fn test_model_ident_empty_when_no_identity_wrapper() {
        let tree = create_test_tree();
        let abstraction = OCLanguageAbstraction::create_from_oc_process_tree(&tree);
        assert!(abstraction.ident.is_empty());
    }

    #[test]
    fn test_model_ident_populated_from_identity_wrapper() {
        let tree = create_identity_test_tree();
        let abstraction = OCLanguageAbstraction::create_from_oc_process_tree(&tree);
        assert!(abstraction.ident.contains(&(
            "o".to_string(),
            "i".to_string(),
            "a".to_string(),
            "b".to_string()
        )));
        assert!(abstraction.ident.contains(&(
            "i".to_string(),
            "o".to_string(),
            "a".to_string(),
            "b".to_string()
        )));
    }

    #[test]
    fn test_abstraction_footprint_matches_raw_footprint() {
        let tree = create_test_tree();
        let ocel = create_test_ocel();
        let locel = IndexLinkedOCEL::from_ocel(ocel);

        let raw = compute_footprint_conformance(&locel, &tree);
        let abstraction_log = OCLanguageAbstraction::create_from_ocel(&locel);
        let abstraction_model = OCLanguageAbstraction::create_from_oc_process_tree(&tree);
        let abstraction =
            compute_footprint_conformance_abstractions(&abstraction_log, &abstraction_model);

        assert!((raw.control_fitness - abstraction.control_fitness).abs() < f64::EPSILON);
        assert!((raw.control_precision - abstraction.control_precision).abs() < f64::EPSILON);
        assert!((raw.multiplicity_fitness - abstraction.multiplicity_fitness).abs() < f64::EPSILON);
        assert!(
            (raw.multiplicity_precision - abstraction.multiplicity_precision).abs() < f64::EPSILON
        );
        assert!((raw.identity_fitness - abstraction.identity_fitness).abs() < f64::EPSILON);
        assert!((raw.identity_precision - abstraction.identity_precision).abs() < f64::EPSILON);
        assert!((raw.overall_fitness - abstraction.overall_fitness).abs() < f64::EPSILON);
        assert!((raw.overall_precision - abstraction.overall_precision).abs() < f64::EPSILON);
    }

    #[test]
    fn test_fitness_precision_computation() {
        let tree = create_test_tree();
        let ocel = create_test_ocel();
        let locel = IndexLinkedOCEL::from_ocel(ocel);

        let time_start = Instant::now();
        let abstraction_tree = OCLanguageAbstraction::create_from_oc_process_tree(&tree);
        let abstraction_log = OCLanguageAbstraction::create_from_ocel(&locel);

        let (fitness, precision) = compute_fitness_precision(&abstraction_log, &abstraction_tree);
        let time_elapsed = time_start.elapsed().as_millis();
        println!("Time elapsed is {time_elapsed}ms");
        println!("Fitness: {fitness}");
        println!("Precision: {precision}");
    }
    #[test]
    fn test_two_equal_ocpts() {
        let ocpt: OCPT = serde_json::from_reader(
            File::open(get_test_data_path().join("ocpt-discovered-im.json")).unwrap(),
        )
        .unwrap();
        let abstraction1 = OCLanguageAbstraction::create_from_oc_process_tree(&ocpt);
        let abstraction2 = OCLanguageAbstraction::create_from_oc_process_tree(&ocpt);
        let (fitness, precision) = compute_fitness_precision(&abstraction1, &abstraction2);
        println!("fitness={}, precision={}", fitness, precision);
        assert!(
            (fitness - 1.0).abs() < f64::EPSILON,
            "Wrong fitness: got {}!={} <- should be this value",
            fitness,
            1.0
        );
        assert!(
            (precision - 1.0).abs() < f64::EPSILON,
            "Wrong precision: got {}!={} <- should be this value",
            precision,
            1.0
        );
    }

    /// Creates a leaf related to the object type `T`
    fn leaf(activity: &str, divergent: bool) -> OCPTNode {
        let mut leaf = OCPTNode::new_leaf(Some(activity.to_string()));
        leaf.add_related_ob_type(&"T".to_string());
        if divergent {
            leaf.add_divergent_ob_type(&"T".to_string());
        }
        leaf
    }

    fn operator(operator_type: OCPTOperatorType, children: Vec<OCPTNode>) -> OCPTNode {
        let mut op = OCPTNode::new_operator(operator_type);
        children.into_iter().for_each(|child| op.add_child(child));
        op
    }

    /// Creates a loop with a silent redo part
    fn tau_loop(body: OCPTNode) -> OCPTNode {
        operator(
            OCPTOperatorType::Loop(None),
            vec![body, OCPTNode::new_leaf(None)],
        )
    }

    /// Asserts the directly-follows pairs (e.g., `"AB BC"`) and divergent activities for `T`
    fn assert_dfr_and_div(root: OCPTNode, expected_dfr: &str, expected_div: &str) {
        let abstraction = OCLanguageAbstraction::create_from_oc_process_tree(&OCPT::new(root));
        let mut dfr: Vec<String> = abstraction.directly_follows_ev_types_per_ob_type["T"]
            .iter()
            .map(|(from, to)| format!("{from}{to}"))
            .collect();
        dfr.sort();
        assert_eq!(dfr.join(" "), expected_dfr);
        let mut div: Vec<String> = abstraction.divergent_ev_type_per_ob_type["T"]
            .iter()
            .cloned()
            .collect();
        div.sort();
        assert_eq!(div.join(" "), expected_div);
    }

    #[test]
    fn test_loop_after_divergent_leaves_keeps_sequence_order() {
        assert_dfr_and_div(
            operator(
                OCPTOperatorType::Sequence,
                vec![leaf("A", true), leaf("B", true), tau_loop(leaf("C", false))],
            ),
            "AA AB AC BA BB BC CC",
            "A B C",
        );
    }

    #[test]
    fn test_sequence_of_loops_keeps_order() {
        assert_dfr_and_div(
            operator(
                OCPTOperatorType::Sequence,
                vec![tau_loop(leaf("A", false)), tau_loop(leaf("B", false))],
            ),
            "AA AB BB",
            "A B",
        );
    }

    #[test]
    fn test_sequence_in_loop_keeps_order() {
        assert_dfr_and_div(
            tau_loop(operator(
                OCPTOperatorType::Sequence,
                vec![leaf("A", false), leaf("B", false), leaf("C", false)],
            )),
            "AB BC CA",
            "A B C",
        );
    }

    #[test]
    fn test_choice_of_loops_stays_exclusive() {
        assert_dfr_and_div(
            operator(
                OCPTOperatorType::ExclusiveChoice,
                vec![tau_loop(leaf("A", false)), tau_loop(leaf("B", false))],
            ),
            "AA BB",
            "A B",
        );
    }

    #[test]
    fn test_explicitly_divergent_leaves_are_unordered() {
        assert_dfr_and_div(
            operator(
                OCPTOperatorType::Sequence,
                vec![leaf("A", true), tau_loop(leaf("B", true))],
            ),
            "AA AB BA BB",
            "A B",
        );
    }

    /// `Sync(m, pr)` over `Sequence(create, ExclusiveChoice(approve, delegate))`
    fn create_sync_choice_tree() -> OCPT {
        let leaf = |activity: &str, ob_types: &[&str]| {
            let mut leaf = OCPTNode::new_leaf(Some(activity.to_string()));
            for ob_type in ob_types {
                leaf.add_related_ob_type(&ob_type.to_string());
            }
            leaf
        };
        let mut create = leaf("create", &["pr", "m", "b"]);
        create.add_divergent_ob_type(&"b".to_string());
        let choice = operator(
            OCPTOperatorType::ExclusiveChoice,
            vec![
                leaf("approve", &["pr", "m"]),
                leaf("delegate", &["pr", "m"]),
            ],
        );
        OCPT::new(operator(
            OCPTOperatorType::IdentityRelation(IdentityRelation {
                left: vec!["m".to_string()],
                right: vec!["pr".to_string()],
                kind: IdentityRelationKind::Sync,
            }),
            vec![operator(OCPTOperatorType::Sequence, vec![create, choice])],
        ))
    }

    /// Asserts identity fitness and precision against [`create_sync_choice_tree`]
    fn assert_identity_scores(log: &OCLanguageAbstraction, fitness: f64, precision: f64) {
        let model = OCLanguageAbstraction::create_from_oc_process_tree(&create_sync_choice_tree());
        let scores = compute_footprint_conformance_abstractions(log, &model);
        assert_eq!(
            (scores.identity_fitness, scores.identity_precision),
            (fitness, precision)
        );
    }

    #[test]
    fn test_identity_without_evidence_across_choice_is_no_violation() {
        let log = linked(ocel!(
            events:
            ("create", ["pr:1", "m:1", "b:1"]),
            ("approve", ["pr:1", "m:1"]),
            ("create", ["pr:2", "m:2", "b:1"]),
            ("delegate", ["pr:2", "m:2"]),
            o2o:
        ));
        // Only `b => pr` and `b => m` are violated in the log; the model allows both.
        assert_identity_scores(&OCLanguageAbstraction::create_from_ocel(&log), 1.0, 0.5);
    }

    #[test]
    fn test_identity_conflict_within_choice_branch_is_violation() {
        let log = linked(ocel!(
            events:
            ("create", ["pr:1", "m:1", "b:1"]),
            ("approve", ["pr:1", "m:2"]),
            ("create", ["pr:2", "m:2", "b:1"]),
            ("delegate", ["pr:2", "m:2"]),
            o2o:
        ));
        // `pr:1` conflicts across create/approve, `m:2` also across approve/delegate.
        assert_identity_scores(&OCLanguageAbstraction::create_from_ocel(&log), 0.25, 0.5);
    }

    #[test]
    fn test_identity_of_activity_missing_in_log_is_no_violation() {
        let log = linked(ocel!(
            events:
            ("create", ["pr:1", "m:1", "b:1"]),
            ("approve", ["pr:1", "m:1"]),
            o2o:
        ));
        assert_identity_scores(&OCLanguageAbstraction::create_from_ocel(&log), 1.0, 0.0);
    }

    #[test]
    fn test_collection_identity_without_evidence_is_no_violation() {
        let approved = linked(ocel!(
            events:
            ("create", ["pr:1", "m:1", "b:1"]),
            ("approve", ["pr:1", "m:1"]),
            o2o:
        ));
        let delegated = linked(ocel!(
            events:
            ("create", ["pr:2", "m:2", "b:1"]),
            ("delegate", ["pr:2", "m:2"]),
            o2o:
        ));
        let log = OCLanguageAbstraction::create_from_ocels([&approved, &delegated]);
        assert_identity_scores(&log, 1.0, 0.0);
    }

    #[test]
    fn test_ocpt_and_ocel() {
        let ocpt: OCPT = serde_json::from_reader(
            File::open(get_test_data_path().join("ocpt-discovered-im.json")).unwrap(),
        )
        .unwrap();
        let ocel = OCEL::import_from_path(
            get_test_data_path()
                .join("ocel")
                .join("order-management.json"),
        )
        .unwrap();
        let locel = IndexLinkedOCEL::from_ocel(ocel);
        let abstraction_model = OCLanguageAbstraction::create_from_oc_process_tree(&ocpt);
        let abstraction_log = OCLanguageAbstraction::create_from_ocel(&locel);
        let (fitness, precision) = compute_fitness_precision(&abstraction_log, &abstraction_model);
        println!("fitness={}, precision={}", fitness, precision);
        assert!(
            (fitness - 1.0).abs() < f64::EPSILON,
            "Wrong fitness: got {}!={} <- should be this value",
            fitness,
            1.0
        );
        const EXPECTED_PRECISION: f64 = 0.6876033057851241;
        assert!(
            (precision - EXPECTED_PRECISION).abs() < 0.00000001,
            "Wrong precision: got {}!={} <- should be this value",
            precision,
            EXPECTED_PRECISION
        );
    }
}
