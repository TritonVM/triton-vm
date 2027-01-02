//! Triton VM's AIR as an arithmetic circuit in static single-assignment form.
//!
//! The circuit is a list of [`Node`]s. A node is a column of the current or
//! the next main or auxiliary row, a [challenge][Challenges], a constant, or
//! the sum or product of two earlier nodes. Every constraint of the AIR is
//! the value of one node. The constraints are those that
//! [`MasterAuxTable`][crate::table::master_table::MasterAuxTable] evaluates,
//! that is, including the constraints that the degree lowering introduces.
//!
//! The build script generates the circuit from the same constraint
//! multicircuit as the constraint evaluation code. The circuit is meant for
//! proof systems that arithmetize the evaluation of the AIR itself, for
//! example as PLONK gates.

use twenty_first::prelude::*;

#[cfg(doc)]
use crate::challenges::Challenges;

/// One node of the AIR's arithmetic circuit. Operands of [`Add`][Node::Add]
/// and [`Mul`][Node::Mul] are indices of earlier nodes.
///
/// Initial, consistency, and terminal constraints refer to a single row. Their
/// columns are [`MainCurr`][Node::MainCurr] and [`AuxCurr`][Node::AuxCurr].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Node {
    /// A column of the current main row.
    MainCurr(usize),

    /// A column of the current auxiliary row.
    AuxCurr(usize),

    /// A column of the next main row.
    MainNext(usize),

    /// A column of the next auxiliary row.
    AuxNext(usize),

    /// An index into [`Challenges`], that is, a
    /// [`ChallengeId`](air::challenge_id::ChallengeId) as `usize`.
    Challenge(usize),

    /// A constant of the base field.
    BConst(BFieldElement),

    /// A constant of the extension field.
    XConst(XFieldElement),

    /// The sum of the two given nodes.
    Add(usize, usize),

    /// The product of the two given nodes.
    Mul(usize, usize),
}

/// The AIR of Triton VM as an arithmetic circuit.
///
/// The [nodes](Self::nodes) are in topological order: every operand of a node
/// has a smaller index than the node. Within each constraint type, every node
/// of the constraint multicircuit occurs once. Across constraint types, nodes
/// are not shared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCircuit {
    pub nodes: &'static [Node],

    /// The output node of each initial constraint, in the order of
    /// `MasterAuxTable::evaluate_initial_constraints`.
    pub initial: &'static [usize],

    /// The output node of each consistency constraint, in the order of
    /// `MasterAuxTable::evaluate_consistency_constraints`.
    pub consistency: &'static [usize],

    /// The output node of each transition constraint, in the order of
    /// `MasterAuxTable::evaluate_transition_constraints`.
    pub transition: &'static [usize],

    /// The output node of each terminal constraint, in the order of
    /// `MasterAuxTable::evaluate_terminal_constraints`.
    pub terminal: &'static [usize],
}

// Defines `NODES`, `INITIAL`, `CONSISTENCY`, `TRANSITION`, and `TERMINAL`. The
// constants of the base and extension field are constructed with the `const`
// functions `BFieldElement::new` and `XFieldElement::new`, which makes the
// circuit a `static` without lazy initialization.
include!(concat!(env!("OUT_DIR"), "/air_circuit.rs"));

/// The AIR of Triton VM as an arithmetic circuit. See [`AirCircuit`].
pub static AIR_CIRCUIT: AirCircuit = AirCircuit {
    nodes: NODES,
    initial: INITIAL,
    consistency: CONSISTENCY,
    transition: TRANSITION,
    terminal: TERMINAL,
};

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use ndarray::Array1;
    use ndarray::ArrayView1;
    use rand::prelude::*;

    use super::*;
    use crate::challenges::Challenges;
    use crate::table::auxiliary_table::Evaluable;
    use crate::table::master_table::MasterAuxTable;
    use crate::table::master_table::MasterMainTable;
    use crate::tests::test;

    /// The values of all nodes of the circuit on the given rows.
    fn evaluate(
        curr_main_row: ArrayView1<XFieldElement>,
        curr_aux_row: ArrayView1<XFieldElement>,
        next_main_row: ArrayView1<XFieldElement>,
        next_aux_row: ArrayView1<XFieldElement>,
        challenges: &Challenges,
    ) -> Vec<XFieldElement> {
        let mut values = Vec::with_capacity(AIR_CIRCUIT.nodes.len());
        for &node in AIR_CIRCUIT.nodes {
            let value = match node {
                Node::MainCurr(i) => curr_main_row[i],
                Node::AuxCurr(i) => curr_aux_row[i],
                Node::MainNext(i) => next_main_row[i],
                Node::AuxNext(i) => next_aux_row[i],
                Node::Challenge(i) => challenges[i],
                Node::BConst(bfe) => bfe.lift(),
                Node::XConst(xfe) => xfe,
                Node::Add(l, r) => values[l] + values[r],
                Node::Mul(l, r) => values[l] * values[r],
            };
            values.push(value);
        }
        values
    }

    #[macro_rules_attr::apply(test)]
    fn nodes_are_in_topological_order() {
        for (index, &node) in AIR_CIRCUIT.nodes.iter().enumerate() {
            if let Node::Add(l, r) | Node::Mul(l, r) = node {
                assert!(l < index && r < index, "node {index}: {node:?}");
            }
        }
    }

    #[macro_rules_attr::apply(test)]
    fn number_of_constraints_matches_master_aux_table() {
        let c = &AIR_CIRCUIT;
        assert_eq!(MasterAuxTable::NUM_INITIAL_CONSTRAINTS, c.initial.len());
        assert_eq!(
            MasterAuxTable::NUM_CONSISTENCY_CONSTRAINTS,
            c.consistency.len()
        );
        assert_eq!(
            MasterAuxTable::NUM_TRANSITION_CONSTRAINTS,
            c.transition.len()
        );
        assert_eq!(MasterAuxTable::NUM_TERMINAL_CONSTRAINTS, c.terminal.len());
    }

    #[macro_rules_attr::apply(test)]
    fn print_size_of_air_circuit() {
        let c = &AIR_CIRCUIT;
        let count = |predicate: fn(&Node) -> bool| c.nodes.iter().filter(|n| predicate(n)).count();
        println!("nodes:        {}", c.nodes.len());
        println!(
            "  MainCurr:   {}",
            count(|n| matches!(n, Node::MainCurr(_)))
        );
        println!("  AuxCurr:    {}", count(|n| matches!(n, Node::AuxCurr(_))));
        println!(
            "  MainNext:   {}",
            count(|n| matches!(n, Node::MainNext(_)))
        );
        println!("  AuxNext:    {}", count(|n| matches!(n, Node::AuxNext(_))));
        println!(
            "  Challenge:  {}",
            count(|n| matches!(n, Node::Challenge(_)))
        );
        println!("  BConst:     {}", count(|n| matches!(n, Node::BConst(_))));
        println!("  XConst:     {}", count(|n| matches!(n, Node::XConst(_))));
        println!("  Add:        {}", count(|n| matches!(n, Node::Add(..))));
        println!("  Mul:        {}", count(|n| matches!(n, Node::Mul(..))));
        println!("constraints:  {}", MasterAuxTable::NUM_CONSTRAINTS);
        println!("  initial:     {}", c.initial.len());
        println!("  consistency: {}", c.consistency.len());
        println!("  transition:  {}", c.transition.len());
        println!("  terminal:    {}", c.terminal.len());
    }

    #[macro_rules_attr::apply(test)]
    fn air_circuit_agrees_with_constraint_evaluation_on_random_rows() {
        let seed = rand::random();
        println!("seed: {seed}");
        let mut rng = StdRng::seed_from_u64(seed);

        let mut random_row = |len| Array1::from_shape_simple_fn(len, || rng.random());
        let curr_main_row = random_row(MasterMainTable::NUM_COLUMNS);
        let curr_aux_row = random_row(MasterAuxTable::NUM_COLUMNS);
        let next_main_row = random_row(MasterMainTable::NUM_COLUMNS);
        let next_aux_row = random_row(MasterAuxTable::NUM_COLUMNS);
        let challenges = Challenges {
            challenges: rng.random(),
        };

        let (cm, ca) = (curr_main_row.view(), curr_aux_row.view());
        let (nm, na) = (next_main_row.view(), next_aux_row.view());
        let ch = &challenges;

        let values = evaluate(cm, ca, nm, na, ch);
        let outputs = |indices: &[usize]| indices.iter().map(|&i| values[i]).collect::<Vec<_>>();

        let c = &AIR_CIRCUIT;
        assert_eq!(
            MasterAuxTable::evaluate_initial_constraints(cm, ca, ch),
            outputs(c.initial)
        );
        assert_eq!(
            MasterAuxTable::evaluate_consistency_constraints(cm, ca, ch),
            outputs(c.consistency)
        );
        assert_eq!(
            MasterAuxTable::evaluate_transition_constraints(cm, ca, nm, na, ch),
            outputs(c.transition)
        );
        assert_eq!(
            MasterAuxTable::evaluate_terminal_constraints(cm, ca, ch),
            outputs(c.terminal)
        );
    }
}
