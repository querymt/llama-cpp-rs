//! A Rust-owned batch of tokens to be decoded or encoded.
//!
//! A [`LlamaBatch`] is a plain buffer. It does not depend on a context or on the llama
//! backend, and it is not tied to llama.cpp's native batch object. When the batch is passed to
//! [`LlamaContext::decode`](crate::context::LlamaContext::decode) or
//! [`LlamaContext::encode`](crate::context::LlamaContext::encode), its contents are copied into
//! a native batch owned by the context.

use crate::token::LlamaToken;
use llama_cpp_sys_2::{llama_pos, llama_seq_id, llama_token};
use std::marker::PhantomData;

/// A batch of tokens, with their positions, sequence ids and output flags.
///
/// The batch is a plain Rust buffer: it can be created, filled and dropped without a context,
/// and it is [`Send`] and [`Sync`].
#[derive(Debug)]
pub struct LlamaBatch<'a> {
    /// The number of tokens the batch can hold. `add` fails once this many tokens were added.
    allocated: usize,
    /// Token ids.
    tokens: Vec<llama_token>,
    /// Token positions. Left empty when `implicit_pos` is set.
    pos: Vec<llama_pos>,
    /// The sequence ids of all tokens, in one flat vector.
    seq_ids: Vec<llama_seq_id>,
    /// How many entries of `seq_ids` belong to each token, in order.
    n_seq_ids: Vec<u32>,
    /// Whether each token produces output (logits / embeddings).
    outputs: Vec<bool>,
    /// Set for batches made by [`LlamaBatch::get_one`]: positions are resolved from the
    /// context's memory every time the batch is submitted, and are never stored here.
    implicit_pos: bool,
    phantom: PhantomData<&'a [LlamaToken]>,
}

/// Errors that can occur when adding a token to a batch.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum BatchAddError {
    /// There was not enough space in the batch to add the token.
    #[error("Insufficient Space of {0}")]
    InsufficientSpace(usize),
    /// Empty buffer is provided for [`LlamaBatch::get_one`]
    #[error("Empty buffer")]
    EmptyBuffer,
}

impl<'a> LlamaBatch<'a> {
    /// Clear the batch. This does not free the memory associated with the batch, but it does reset
    /// the number of tokens to 0.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.pos.clear();
        self.seq_ids.clear();
        self.n_seq_ids.clear();
        self.outputs.clear();
    }

    /// add a token to the batch for sequences `seq_ids` at position `pos`. If `logits` is true, the
    /// token will be initialized and can be read from after the next decode.
    ///
    /// Only the capacity is checked here. A token with an empty `seq_ids` is accepted, and is
    /// rejected when the batch is submitted.
    ///
    /// # Panics
    ///
    /// - [`seq_ids.len()`] does not fit into a [`u32`]
    ///
    /// # Errors
    ///
    /// returns a error if there is insufficient space in the buffer
    pub fn add(
        &mut self,
        LlamaToken(id): LlamaToken,
        pos: llama_pos,
        seq_ids: &[i32],
        logits: bool,
    ) -> Result<(), BatchAddError> {
        if self.tokens.len() >= self.allocated {
            return Err(BatchAddError::InsufficientSpace(self.allocated));
        }
        self.tokens.push(id);
        self.pos.push(pos);
        self.n_seq_ids
            .push(u32::try_from(seq_ids.len()).expect("cannot fit seq_ids.len() into a u32"));
        self.seq_ids.extend_from_slice(seq_ids);
        self.outputs.push(logits);
        Ok(())
    }

    /// Add a sequence of tokens to the batch for the given sequence id. If `logits_all` is true, the
    /// tokens will be initialized and can be read from after the next decode.
    ///
    /// Either way the last token in the sequence will have its logits set to `true`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is insufficient space in the buffer
    ///
    /// # Panics
    ///
    /// - [`n_tokens - 1`] does not fit into a [`llama_pos`]
    pub fn add_sequence(
        &mut self,
        tokens: &[LlamaToken],
        seq_id: i32,
        logits_all: bool,
    ) -> Result<(), BatchAddError> {
        let n_tokens_0 = self.tokens.len();
        let n_tokens = tokens.len();

        if self.allocated < n_tokens_0 + n_tokens {
            return Err(BatchAddError::InsufficientSpace(self.allocated));
        }

        let last_index = llama_pos::try_from(n_tokens.saturating_sub(1))
            .expect("cannot fit n_tokens into a llama_pos");
        for (i, token) in (0..).zip(tokens.iter()) {
            self.add(*token, i, &[seq_id], logits_all || i == last_index)?;
        }

        Ok(())
    }

    /// Create a new `LlamaBatch` that can contain up to `n_tokens` tokens.
    ///
    /// The capacity is reserved up front, so adding tokens that belong to a single sequence
    /// and clearing the batch do not allocate.
    ///
    /// Creating and dropping a batch does not need a backend:
    ///
    /// ```
    /// # use llama_cpp_2::llama_batch::LlamaBatch;
    /// let batch = LlamaBatch::new(512, 1);
    /// drop(batch);
    /// ```
    ///
    /// # Arguments
    ///
    /// - `n_tokens`: the maximum number of tokens that can be added to the batch
    /// - `n_seq_max`: kept for compatibility, it has no effect. A token may carry any number of
    ///   sequence ids; they are checked against the context's `n_seq_max` when the batch is
    ///   decoded.
    ///
    /// # Panics
    ///
    /// Panics if `n_tokens` is greater than `i32::MAX`.
    #[must_use]
    pub fn new(n_tokens: usize, _n_seq_max: i32) -> Self {
        let _ = i32::try_from(n_tokens).expect("cannot fit n_tokens into a i32");
        LlamaBatch {
            allocated: n_tokens,
            tokens: Vec::with_capacity(n_tokens),
            pos: Vec::with_capacity(n_tokens),
            seq_ids: Vec::with_capacity(n_tokens),
            n_seq_ids: Vec::with_capacity(n_tokens),
            outputs: Vec::with_capacity(n_tokens),
            implicit_pos: false,
            phantom: PhantomData,
        }
    }

    /// Return batch for single sequence of tokens
    ///
    /// All tokens are put on sequence 0, and only the last token requests output. Positions are
    /// not stored: each time the batch is submitted they continue from the current end of
    /// sequence 0 in the context's memory.
    ///
    /// The tokens are copied, so the batch does not borrow `tokens`.
    ///
    /// NOTE: this is a helper function to facilitate transition to the new batch API
    ///
    /// # Errors
    /// If the provided token buffer is empty.
    ///
    /// # Panics
    /// If the number of tokens in ``tokens`` exceeds [`i32::MAX`].
    pub fn get_one(tokens: &'a [LlamaToken]) -> Result<Self, BatchAddError> {
        if tokens.is_empty() {
            return Err(BatchAddError::EmptyBuffer);
        }
        let n = tokens.len();
        let _ = i32::try_from(n).expect("number of tokens exceeds i32::MAX");
        let mut outputs = vec![false; n];
        outputs[n - 1] = true;
        Ok(Self {
            // A `get_one` batch has no spare capacity: `add` always fails on it.
            allocated: 0,
            tokens: tokens.iter().map(|t| t.0).collect(),
            pos: Vec::new(),
            seq_ids: vec![0; n],
            n_seq_ids: vec![1; n],
            outputs,
            implicit_pos: true,
            phantom: PhantomData,
        })
    }

    /// Returns the number of tokens in the batch.
    ///
    /// # Panics
    ///
    /// Panics if the number of tokens does not fit into an `i32` (impossible for batches made
    /// with [`LlamaBatch::new`]).
    #[must_use]
    pub fn n_tokens(&self) -> i32 {
        i32::try_from(self.tokens.len()).expect("n_tokens fits into an i32")
    }

    /// Token ids, in batch order.
    pub(crate) fn tokens(&self) -> &[llama_token] {
        &self.tokens
    }

    /// Explicit token positions. Empty for batches with implicit positions.
    pub(crate) fn positions(&self) -> &[llama_pos] {
        &self.pos
    }

    /// Output flags, in batch order.
    pub(crate) fn outputs(&self) -> &[bool] {
        &self.outputs
    }

    /// Whether positions are resolved from the context's memory on every submission.
    pub(crate) fn has_implicit_pos(&self) -> bool {
        self.implicit_pos
    }

    /// The sequence ids of each token, in batch order.
    pub(crate) fn seq_ids_per_token(&self) -> impl Iterator<Item = &[llama_seq_id]> {
        let mut rest = self.seq_ids.as_slice();
        self.n_seq_ids.iter().map(move |&n| {
            let (head, tail) = rest.split_at(n as usize);
            rest = tail;
            head
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static_assertions::assert_impl_all!(LlamaBatch<'static>: Send, Sync);

    fn tok(id: i32) -> LlamaToken {
        LlamaToken::new(id)
    }

    /// "Adding past capacity fails"
    #[test]
    fn adding_past_capacity_fails() {
        let mut batch = LlamaBatch::new(2, 1);
        batch.add(tok(1), 0, &[0], false).unwrap();
        batch.add(tok(2), 1, &[0], false).unwrap();
        assert_eq!(
            batch.add(tok(3), 2, &[0], false),
            Err(BatchAddError::InsufficientSpace(2))
        );
        assert_eq!(batch.n_tokens(), 2);
    }

    /// "Empty get_one rejected"
    #[test]
    fn empty_get_one_rejected() {
        assert_eq!(
            LlamaBatch::get_one(&[]).unwrap_err(),
            BatchAddError::EmptyBuffer
        );
    }

    /// "Clear resets count"
    #[test]
    fn clear_resets_count() {
        let mut batch = LlamaBatch::new(3, 1);
        for i in 0..3 {
            batch.add(tok(i), i, &[0], false).unwrap();
        }
        batch.clear();
        assert_eq!(batch.n_tokens(), 0);
        for i in 0..3 {
            batch.add(tok(i), i, &[0], false).unwrap();
        }
        assert_eq!(batch.n_tokens(), 3);
    }

    /// "More sequence ids than n_seq_max" (the add half)
    #[test]
    fn more_sequence_ids_than_n_seq_max() {
        let mut batch = LlamaBatch::new(4, 1);
        batch.add(tok(7), 0, &[0, 1, 2], true).unwrap();
        batch.add(tok(8), 1, &[3], false).unwrap();
        let ids: Vec<&[i32]> = batch.seq_ids_per_token().collect();
        assert_eq!(ids, vec![&[0, 1, 2][..], &[3][..]]);
    }

    /// An empty sequence list is still accepted by `add`.
    #[test]
    fn empty_seq_ids_accepted_by_add() {
        let mut batch = LlamaBatch::new(1, 1);
        batch.add(tok(7), 0, &[], true).unwrap();
        let ids: Vec<&[i32]> = batch.seq_ids_per_token().collect();
        let empty: &[i32] = &[];
        assert_eq!(ids, vec![empty]);
    }

    /// "Batch dropped without a backend": nothing here initialises llama.cpp.
    #[test]
    fn batch_dropped_without_a_backend() {
        let mut batch = LlamaBatch::new(8, 4);
        batch.add(tok(1), 0, &[0, 1], true).unwrap();
        drop(batch);
        let tokens = [tok(1), tok(2)];
        drop(LlamaBatch::get_one(&tokens).unwrap());
    }

    /// Fill, clear and refill with single-sequence tokens leave all capacities unchanged.
    #[test]
    fn refill_does_not_reallocate() {
        let mut batch = LlamaBatch::new(16, 1);
        let caps = |b: &LlamaBatch<'_>| {
            [
                b.tokens.capacity(),
                b.pos.capacity(),
                b.seq_ids.capacity(),
                b.n_seq_ids.capacity(),
                b.outputs.capacity(),
            ]
        };
        let before = caps(&batch);
        for round in 0..3 {
            for i in 0..16 {
                batch.add(tok(i), i, &[0], round == 0).unwrap();
            }
            assert_eq!(caps(&batch), before);
            batch.clear();
            assert_eq!(caps(&batch), before);
        }
    }

    #[test]
    fn get_one_shape() {
        let tokens = [tok(5), tok(6), tok(7)];
        let mut batch = LlamaBatch::get_one(&tokens).unwrap();
        assert_eq!(batch.n_tokens(), 3);
        assert!(batch.has_implicit_pos());
        assert!(batch.positions().is_empty());
        assert_eq!(batch.outputs(), &[false, false, true]);
        assert_eq!(batch.tokens(), &[5, 6, 7]);
        assert!(batch.seq_ids_per_token().all(|s| s == [0]));
        // `get_one` batches have no spare capacity.
        assert_eq!(
            batch.add(tok(8), 3, &[0], true),
            Err(BatchAddError::InsufficientSpace(0))
        );
        batch.clear();
        assert!(batch.has_implicit_pos());
    }

    #[test]
    fn add_sequence_sets_positions_and_last_output() {
        let mut batch = LlamaBatch::new(4, 1);
        batch
            .add_sequence(&[tok(1), tok(2), tok(3)], 2, false)
            .unwrap();
        assert_eq!(batch.positions(), &[0, 1, 2]);
        assert_eq!(batch.outputs(), &[false, false, true]);
        assert!(batch.seq_ids_per_token().all(|s| s == [2]));
        assert_eq!(
            batch.add_sequence(&[tok(4), tok(5)], 2, false),
            Err(BatchAddError::InsufficientSpace(4))
        );
    }
}
