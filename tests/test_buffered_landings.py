from pickvar.buffered_landings import reconcile_buffered_landings


def settled(frame=30, verdict="IN", scene=1, xy=(100., 200.)):
    return dict(type="bounce", frame=round(frame), frame_exact=frame,
                ground_frame=frame, t=frame/30, ground_contact="estimated",
                scene_id=scene, image_xy=list(xy), verdict=verdict,
                event_status="settled", verified_boundary=True)


def final(frame=30, verdict="IN", scene=1, xy=(100., 200.)):
    event=settled(frame,verdict,scene,xy)
    event.pop("event_status")
    event.pop("verified_boundary")
    event.update(result_kind="single_camera_estimate",
                 decision_code=1 if verdict=="IN" else 2)
    return event


def test_empty_final_does_not_erase_settled_calls():
    calls,audit=reconcile_buffered_landings([settled(),settled(60,"OUT")],[],30)
    assert [e["decision_code"] for e in calls]==[1,2]
    assert audit["preserved"]==2 and audit["published"]==2
    assert all(e["result_kind"]=="single_camera_estimate" for e in calls)


def test_final_matches_once_adds_new_and_preserves_unmatched():
    calls,audit=reconcile_buffered_landings(
        [settled(),settled(60,"OUT")],[final(31),final(90)],30)
    assert len(calls)==3
    assert [e["ground_frame"] for e in calls]==[30,60,90]
    assert audit["matched"]==1 and audit["added"]==1 and audit["preserved"]==1


def test_explicit_final_correction_is_audited():
    calls,audit=reconcile_buffered_landings([settled()],[final(31,"OUT")],30)
    assert len(calls)==1 and calls[0]["verdict"]=="OUT"
    assert audit["corrections"][0]["previous"]=="IN"
    assert audit["corrections"][0]["corrected"]=="OUT"


def test_provisional_and_unsafe_calls_never_restored():
    unsafe=[dict(settled(),event_status="provisional"),
            dict(settled(),verified_boundary=False),
            dict(settled(),ground_contact="unconfirmed"),
            dict(settled(),net_contact=True),
            dict(settled(),occluded=True)]
    calls,_=reconcile_buffered_landings(unsafe,[dict(final(),ground_contact="unconfirmed")],30)
    assert calls==[]


def test_no_merge_across_camera_scenes_or_distant_locations():
    calls,audit=reconcile_buffered_landings([settled()],[final(30,scene=2),final(30,xy=(400,500))],30)
    assert len(calls)==3 and audit["matched"]==0


def test_actual_video_pts_preserved():
    calls,_=reconcile_buffered_landings([settled(30.5)],[],30,{30:1.12,31:1.16})
    assert abs(calls[0]["ground_time"]-1.14)<1e-9
