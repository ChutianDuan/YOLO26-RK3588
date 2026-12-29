#include "metrics/dual_live_stats.h"
#include "tracking/byte_tracker.h"
#include "tracking/person_reid.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace yolo;
using namespace yolo::reid;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

Detection person(float x, float y) {
    return {0, 0.92F, x, y, x + 28, y + 65};
}

void crossing() {
    // 仅验证跟踪器状态机，给定检测框无法衡量端到端视觉精度。
    ByteTracker tracker;
    std::vector<DetectionMatch> matches;
    int forward = 0, reverse = 0;
    for (int i = 0; i <= 50; ++i) {
        const double now = 1000.0 + i * 1000.0 / 30;
        auto a = person(20 + 4 * i, 90), b = person(220 - 4 * i, 116);
        if (i == 18) a.score = 0.3F;
        const bool missing = i >= 10 && i <= 12;
        std::vector<Detection> seen{b};
        if (!missing) seen.insert(a.x1 < b.x1 ? seen.begin() : seen.end(), a);
        const auto snapshot = tracker.updateAt(seen, i, now, &matches);
        require(matches.size() == seen.size(), "dropped visible actor or treated a prediction as detection");
        if (!i) {
            forward = matches.at(0).track_id;
            reverse = matches.at(1).track_id;
            require(forward != reverse, "two detections share a local ID");
        }
        for (const auto& match : matches) {
            const auto& d = seen.at(match.detection_index);
            require(match.track_id == (d.y1 == a.y1 ? forward : reverse),
                    "crossing, occlusion or confidence change swapped local IDs");
        }
        if (missing) {
            const auto projected = snapshot.predictDetailedAt(now + 10, 500, 800, 600);
            require(projected.size() == 2 && projected.at(0).lost &&
                    projected.at(0).last_detection_sequence == 9, "projection refreshed a missing observation");
        }
        if (i == 50) {
            require(snapshot.predictAt(now - 1, 500, 800, 600).empty(), "future correction leaked into the past");
            require(snapshot.predictAt(now + 501, 500, 800, 600).empty(), "expired projection survived");
        }
    }
    tracker.updateAt({person(221, 90)}, 51, 3800, &matches);
    require(matches.empty(), "retained a local ID across a gap longer than 1 second");
    tracker.updateAt({person(225, 90)}, 52, 3834, &matches);
    require(matches.size() == 1 && matches[0].track_id != forward, "new track did not receive a fresh ID");
}

void occludingClass() {
    ByteTracker tracker;
    std::vector<DetectionMatch> matches;
    const auto a = person(40, 80);
    auto b = a;
    b.class_id = 1;
    for (int i = 0; i < 4; ++i) tracker.updateAt({a}, i, 1000 + 33 * i, &matches);
    const int first = matches.at(0).track_id;
    tracker.updateAt({b}, 4, 1132, &matches);
    tracker.updateAt({b}, 5, 1165, &matches);
    require(matches.size() == 1 && matches[0].track_id != first,
            "lost person suppressed a fully overlapping object from another class");
    const int second = matches[0].track_id;
    tracker.updateAt({b, a}, 6, 1198, &matches);
    require(matches.size() == 2 && matches.at(0).track_id == first && matches.at(0).detection_index == 1 &&
            matches.at(1).track_id == second && matches.at(1).detection_index == 0,
            "occlusion broke the original detection indices or IDs");
}

Feature feature(int camera, int local_id, double time, size_t axis) {
    Embedding embedding{};
    embedding.at(axis) = 1;
    return {{camera, local_id, 12, 41, time, 2, person(10, 20)}, embedding, 1, 4, time + 50};
}

void settlement() {
    FeatureBatches batches;
    auto queued = batches.advance(0, 1010, true);
    auto running = batches.advance(1, 1040, true);
    require(queued && running, "both views need a crop lease");
    require(batches.submit(feature(0, 1, 1010, 0)), "lost first camera");
    queued.reset();
    batches.advance(0, 1100, false);
    require(!batches.take(1140, false), "finalized before the other camera advanced");
    batches.advance(1, 1110, false);
    require(!batches.take(1145, false), "OSNet in flight at early settlement");
    require(batches.submit(feature(1, 3, 1040, 0)), "lost second camera");
    running.reset();
    auto batch = batches.take(1150, false);
    require(batch && batch->features.size() == 2 && batch->end_ms == 1100,
            "waited for the timeout after all tracks and crops completed");
    require(!batches.submit(feature(0, 1, 1010, 0)), "reopened an earlier batch");

    auto stale = batches.advance(0, 1201, true);
    batches.advance(1, 1390, true);  // LatestSlot replacement without a callback
    batches.advance(0, 1400, false);
    batches.advance(1, 1410, false);
    require(!batches.take(1799, false), "later empty batch overtook outstanding work");
    require(batches.take(1800, false)->end_ms == 1300, "stalled after the age limit");
    require(!batches.submit(feature(0, 2, 1201, 0)), "late embedding survived expiration");
    require(batches.take(1801, false)->end_ms == 1400, "dropped work did not release its lease");
    batches.advance(0, 1850, true);
    require(batches.take(1860, true).has_value() && !batches.take(1860, true),
            "EOF flush did not drain the last batch exactly once");
}

void replayBatchOrigin() {
    // 相同的相对时间，两次启动仅相差 90 ms。较强的第二个候选必须仍在同一批。
    for (double start : {1000., 1090., 1000.1, 1090.1}) {
        FeatureBatches batches(start);
        Associator ids;
        auto weaker = feature(1, 2, start + 5, 0);
        weaker.embedding[0] = .8F;
        weaker.embedding[1] = .6F;
        for (const auto& item : {feature(0, 1, start, 0), weaker, feature(1, 3, start + 38, 0)}) {
            const auto& obs = item.observation;
            ids.observe(obs.camera_id, obs.local_id, obs.timestamp_ms);
            auto token = batches.advance(obs.camera_id, obs.timestamp_ms, true);
            require(token && batches.submit(item), "lost a replay candidate");
        }
        batches.advance(0, start + 100, false);
        batches.advance(1, std::nextafter(start + 100, start), false);
        require(!batches.take(start + 101, false), "settled before both views crossed the replay boundary");
        batches.advance(1, start + 100, false);
        auto batch = batches.take(start + 102, false);
        require(batch && batch->end_ms == start + 100 && batch->features.size() == 3,
                "host clock phase split a replay batch");
        const auto matched = ids.apply(batch->features, batch->end_ms);
        require(matched.size() == 3 && matched[0].global_id == matched[2].global_id &&
                matched[0].global_id != matched[1].global_id, "replay phase changed identity assignment");

        auto in_flight = batches.advance(0, start + 100, true);
        require(in_flight && !batches.take(start + 699.99, false), "replay crop expired before batch end + TTL");
        auto expired = batches.take(start + 700, false);
        require(expired && expired->end_ms == start + 200 && !batches.submit(feature(0, 4, start + 100, 0)),
                "replay batch expiry missed the source-time deadline");
    }
}

void handoff() {
    Associator ids;
    std::vector<Feature> entrants{feature(0, 1, 1010, 0), feature(0, 2, 1020, 1),
                                  feature(1, 3, 1030, 1), feature(1, 4, 1040, 0)};
    for (const auto& item : entrants) {
        const auto& obs = item.observation;
        ids.observe(obs.camera_id, obs.local_id, obs.timestamp_ms);
    }
    const auto paired = ids.apply(entrants, 1100);
    const auto person_a = paired.at(0).global_id, person_b = paired.at(1).global_id;
    require(paired.size() == 4 && person_a && person_b && person_a != person_b &&
            paired.at(2).global_id == person_b && paired.at(3).global_id == person_a &&
            std::string_view(paired.at(0).method) == "peer" && paired.at(0).similarity == 1.F,
            "peer assignment ignored appearance or one-to-one constraint");
    ids.observe(1, 5, 1110);
    const auto occupied = ids.apply({feature(1, 5, 1110, 0)}, 1200);
    require(occupied.at(0).global_id != person_a && ids.globalId(1, 4, 1200) == person_a,
            "a new local track stole an active identity");
    ids.observe(0, 1, 2010);
    const auto retained = ids.apply({feature(0, 1, 2010, 0)}, 2100);
    require(retained.at(0).global_id == person_a && std::string_view(retained.at(0).method) == "retained" &&
            !retained[0].similarity, "retained binding invented a new match score");
    ids.observe(1, 6, 3800);
    const auto recovered = ids.apply({feature(1, 6, 3800, 0)}, 3900);
    require(recovered.at(0).global_id == person_a && !ids.globalId(1, 4, 3900) &&
            ids.globalId(1, 6, 3900) == person_a, "handoff did not transfer camera ownership");
    live::DualLiveStats stats(1000, 0, 10);
    const auto row = stats.associationEvent(recovered[0], 4400);
    require(row.at("method") == "gallery" && row.at("similarity") == 1.0 && row.at("core") == 2 &&
            row.at("camera_id") == 1 && row.at("frame_id") == 12 && row.at("det_id") == 2 &&
            row.at("completed_ms") == 3850 && row.at("association_age_ms") == 600,
            "association cannot be traced back to its source frame");
    ids.observe(0, 7, 6810);
    require(ids.apply({feature(0, 7, 6810, 0)}, 6900).at(0).global_id != person_a,
            "stale handoff ignored the 3 second window");
    require(ids.apply({feature(1, 6, 3810, 0)}, 7000).empty(), "late embedding resurrected an expired track");
}

void galleryAge() {
    auto tookIdentity = [](double timestamp) {
        Associator ids;
        ids.observe(0, 1, 1050);
        ids.observe(1, 2, 1050);
        const auto owner = ids.apply({feature(0, 1, 1050, 0), feature(1, 2, 1050, 0)}, 1100).at(0).global_id;
        ids.observe(1, 3, timestamp);
        const auto newcomer = ids.apply({feature(1, 3, timestamp, 0)}, 2100).at(0).global_id;
        require(bool(ids.globalId(1, 2, 2100)) == (owner != newcomer), "inconsistent camera owner");
        return owner == newcomer;
    };
    require(!tookIdentity(2010) && !tookIdentity(2050) && tookIdentity(2051),
            "batch settlement time overrode the camera owner's active interval");

    auto recentObservation = [](double timestamp, bool advanced = false, bool resample = false) {
        Associator ids;
        ids.observe(0, 1, 1000);
        const auto original = ids.apply({feature(0, 1, 1000, 0)}, 1100).at(0).global_id;
        // Later observations alone must not refresh a sample. Only the resample case adds a feature.
        for (double t : {1900., 2800., 3300.}) ids.observe(0, 1, t);
        if (resample)
            require(ids.apply({feature(0, 1, 3300, 0)}, 3400).at(0).global_id == original,
                    "new appearance lost a valid binding");
        ids.observe(1, 7, timestamp);
        // Camera 0 may advance while camera 1's OSNet job is still pending.
        if (advanced) ids.observe(0, 1, 4050);
        const auto match = ids.apply({feature(1, 7, timestamp, 0)}, (std::floor(timestamp / 100) + 1) * 100);
        require(match.size() == 1, "missing association for the new local track");
        const bool linked = match.front().global_id == original;
        require(linked || (std::string_view(match.front().method) == "new" && !match.front().similarity),
                "expired gallery invented a match score");
        return linked;
    };
    require(recentObservation(4000), "gallery excluded the exact 3 second sample boundary");
    require(!recentObservation(4001), "gallery kept a feature past its own expiry");
    require(!recentObservation(5500), "a later observation extended an expired gallery feature");
    require(recentObservation(5500, false, true), "a fresh appearance did not extend the gallery lifetime");
    for (const double t : {3900., 4000., 4000.01}) {
        require(recentObservation(t) == (t <= 4000.) && recentObservation(t, true) == (t <= 4000.),
                "a later small box changed the gallery decision for an earlier query");
    }

    auto mixed = [](size_t query_axis) {
        Associator ids;
        for (size_t i = 0; i < 3; ++i) {
            const double t = 1000. * (i + 1);
            ids.observe(0, 1, t);
            ids.apply({feature(0, 1, t, i)}, t + 100);
        }
        const auto original = ids.globalId(0, 1, 4200);
        ids.observe(1, 7, 4200);
        const auto match = ids.apply({feature(1, 7, 4200, query_axis)}, 4300).at(0);
        // Only axes 1 and 2 are current. Their normalized mean scores ~0.707 for either axis.
        require(original && match.global_id == *original && match.similarity &&
                std::abs(*match.similarity - std::sqrt(.5F)) < 1e-5F,
                "gallery used an expired sample or ignored a valid sample in the mean");
    };
    mixed(1);
    mixed(2);
}

void gating() {
    for (float cosine : {0.649F, 0.65F, 0.8F}) {
        Associator ids;
        ids.observe(0, 1, 1000);
        ids.observe(1, 2, 1010);
        auto right = feature(1, 2, 1010, 1);
        right.embedding[0] = cosine;
        right.embedding[1] = std::sqrt(1 - cosine * cosine);
        const auto matched = ids.apply({feature(0, 1, 1000, 0), right}, 1100);
        require((matched.at(0).global_id == matched.at(1).global_id) == (cosine >= 0.65F),
                "cosine gate merged an impostor or rejected an exact-threshold match");
    }
    Embedding invalid{};
    require(!normalize(invalid), "zero-norm embedding accepted");
    invalid[0] = std::numeric_limits<float>::infinity();
    require(!normalize(invalid), "nonfinite embedding accepted");
    invalid[0] = 4;
    require(normalize(invalid) && invalid[0] == 1, "incorrect L2 normalization");
    auto box = person(60, 60);
    box.visible_fraction = 0.49F;
    require(cropRegion(box, 200, 200).empty(), "severely clipped crop accepted");
    box.visible_fraction = 0.50F;
    const auto crop = cropRegion(box, 200, 200);
    cv::Mat bgr(200, 200, CV_8UC3, cv::Scalar(11, 22, 33)), resized, rgb;
    prepareCrop(bgr, crop, resized, rgb);
    require(rgb.cols == 128 && rgb.rows == 256 && rgb.isContinuous() &&
            rgb.at<cv::Vec3b>(130, 80) == cv::Vec3b(33, 22, 11), "OSNet crop layout/channel order changed");
}
}  // namespace

int main() {
    try {
        crossing();
        occludingClass();
        settlement();
        replayBatchOrigin();
        handoff();
        galleryAge();
        gating();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
