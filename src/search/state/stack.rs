use super::move_context::MoveContext;
use crate::Move;
use crate::search::constants::MAX_PV_LENGTH;
use arrayvec::ArrayVec;

// Stored deepest move first, with the immediate move last.
pub(in crate::search) type PrincipalVariation = ArrayVec<Move, MAX_PV_LENGTH>;

// Each recursive call owns a frame, including verification searches at the same ply.
pub(in crate::search) struct SearchStack {
    pub(in crate::search) pv: PrincipalVariation,
    pub(in crate::search) move_context: MoveContext,
    pub(in crate::search) ply: u16,
    pub(in crate::search) allow_null_move: bool,
    pub(in crate::search) excluded_move: Option<Move>,
}

impl SearchStack {
    #[inline]
    pub(in crate::search) fn new(move_context: MoveContext, ply: u16) -> Self {
        Self {
            pv: PrincipalVariation::new(),
            move_context,
            ply,
            allow_null_move: true,
            excluded_move: None,
        }
    }
}

pub(in crate::search) fn update_pv(
    pv: &mut PrincipalVariation,
    mv: Move,
    child: &PrincipalVariation,
) {
    pv.clear();
    let child = if child.is_full() {
        &child[1..]
    } else {
        &child[..]
    };
    pv.extend(child.iter().copied());
    pv.push(mv);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pv_updates_preserve_reverse_order_and_drop_the_deepest_move_at_capacity() {
        let first: Move = "e2e4".parse().unwrap();
        let reply: Move = "e7e5".parse().unwrap();
        let deepest: Move = "g1f3".parse().unwrap();
        let child = [deepest, reply].into_iter().collect();
        let mut pv = PrincipalVariation::new();
        update_pv(&mut pv, first, &child);
        assert_eq!(pv.as_slice(), &[deepest, reply, first]);
        let mut child = PrincipalVariation::new();
        child.push(deepest);
        child.extend(std::iter::repeat_n(reply, MAX_PV_LENGTH - 1));
        update_pv(&mut pv, first, &child);
        assert_eq!(pv.len(), MAX_PV_LENGTH);
        assert_eq!(pv.first(), Some(&reply));
        assert_eq!(pv.last(), Some(&first));
        assert_eq!(child.first(), Some(&deepest));
    }
}
