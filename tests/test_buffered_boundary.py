from pickvar.near_court import verified_buffered_boundary


def test_buffered_boundary_does_not_call_airborne_or_close_ball_out():
    confirmed = dict(ground_contact="confirmed", ground_evidence="shadow_convergence", signed_dist_m=-.5)
    assert verified_buffered_boundary(confirmed, None, .1, 0., .04)[0] == "OUT"
    assert verified_buffered_boundary(dict(confirmed, signed_dist_m=.5), None, .1, 0., .04)[0] == "IN"
    assert verified_buffered_boundary(dict(confirmed, signed_dist_m=-.03), None, .1, 0., .04)[0] is None
    assert verified_buffered_boundary(dict(confirmed, ground_contact="unconfirmed"), None, .1, 0., .04)[0] is None
    assert verified_buffered_boundary(confirmed, "possible_airborne_or_player_contact", .1, 0., .04)[0] is None
    assert verified_buffered_boundary(dict(confirmed, net_contact=True), None, .1, 0., .04)[0] is None


def test_estimated_contact_requires_measured_bracket_and_valid_fit():
    event = dict(ground_contact="estimated", signed_dist_m=-.5, frame_exact=10.5,
                 ground_evidence="measured_flight_break",
                 measured_fit=dict(support_frames=[7,8,9,11,12,13], fit_residual_px=1., leg_mismatch_px=1.))
    assert verified_buffered_boundary(event, None, .1, 0., .04)[0] == "OUT"
    assert verified_buffered_boundary(dict(event, measured_fit={}), None, .1, 0., .04)[0] is None
    assert verified_buffered_boundary(dict(event, measured_fit=dict(event["measured_fit"],fit_residual_px=None)), None, .1, 0., .04)[0] is None


def test_user_point_policy_classifies_line_without_bypassing_ground_checks():
    event=dict(ground_contact='confirmed',ground_evidence='shadow_convergence',signed_dist_m=0.)
    assert verified_buffered_boundary(event,None,.1,0.,.04,point_policy=True)[0]=='IN'
    assert verified_buffered_boundary(dict(event,signed_dist_m=-.03),None,.1,0.,.04,point_policy=True)[0]=='OUT'
    assert verified_buffered_boundary(dict(event,ground_contact='unconfirmed'),None,.1,0.,.04,point_policy=True)[0] is None
    assert verified_buffered_boundary(event,'possible_airborne_or_player_contact',.1,0.,.04,point_policy=True)[0] is None
