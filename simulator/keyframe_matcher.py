import core

class KeyframeMatcher:
    def __init__(self, step: int) -> None:
        self.step = step
    
    def _match_frames(self, fobs1: core.FrameObservations, fobs2: core.FrameObservations) -> core.FrameObservationMatch | None:
            obs1_dict = {obs.feature_id: obs for obs in fobs1.observations}
            obs2_dict = {obs.feature_id: obs for obs in fobs2.observations}
            
            common_ids = sorted(list(set(obs1_dict.keys()).intersection(set(obs2_dict.keys()))))
            if not common_ids:
                return None
                
            pts2d_1 = [(obs1_dict[fid].x, obs1_dict[fid].y) for fid in common_ids]
            pts2d_2 = [(obs2_dict[fid].x, obs2_dict[fid].y) for fid in common_ids]
            
            return core.FrameObservationMatch(
                frame1_id=fobs1.frame_idx,
                frame2_id=fobs2.frame_idx,
                pts2d_1=pts2d_1,
                pts2d_2=pts2d_2
            )

    def find_matches(self, frames_observations: list[core.FrameObservations]) -> list[core.FrameObservationMatch]:
        results = []
        for i in range(0, len(frames_observations) - self.step, self.step):
            f1 = i
            f2 = i + self.step
            match = self._match_frames(frames_observations[f1], frames_observations[f2])
            if match:
                results.append(match)
        return results