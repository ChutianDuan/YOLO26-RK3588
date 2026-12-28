#include "camera/common/web_frames.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

namespace {
using namespace yolo::live;
using Json = nlohmann::json;
namespace fs = std::filesystem;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template <typename Function> void rejects(Function fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid web frame input accepted");
}

struct Fixture {
    char path[64] = "/tmp/vision-web-frames-XXXXXX";
    Fixture() { require(mkdtemp(path), "cannot create temporary directory"); }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::vector<unsigned char> image(int width, int height, int channel, bool progressive = false) {
    std::vector<unsigned char> jpeg;
    const cv::Mat frame(height, width, CV_8UC3, cv::Scalar(32, 64, channel));
    require(cv::imencode(".jpg", frame, jpeg, {cv::IMWRITE_JPEG_PROGRESSIVE, progressive}),
            "JPEG encoder unavailable");
    return jpeg;
}

void layout() {
    auto valid = image(800, 600, 32);
    auto accepts = [](const auto& jpeg) { return hasMjpegLayout(jpeg.data(), jpeg.size()); };
    require(accepts(valid), "valid baseline JPEG rejected");
    require(!accepts(image(800, 600, 33, true)) && !accepts(image(801, 600, 34)) &&
            !accepts(image(800, 601, 35)), "wrong JPEG layout accepted");
    for (size_t bytes = 0; bytes < valid.size(); ++bytes)
        require(!hasMjpegLayout(valid.data(), bytes), "truncated fixture accepted");
    valid.push_back(0);
    require(accepts(valid), "zero padding after EOI rejected");
    valid[4] = valid[5] = 0xff;
    require(!accepts(valid), "oversized header segment accepted");

    // 只验证头尾和采样布局。UVC 可以省略 APP0、DHT，实际分辨率由 SOF0 决定。
    std::vector<unsigned char> uvc{
        0xff, 0xd8,
        0xff, 0xc0, 0, 17, 8, 2, 88, 3, 32, 3, 1, 0x21, 0, 2, 0x11, 1, 3, 0x11, 1,
        0xff, 0xda, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0,
        42, 0xff, 0xd9, 0xff, 0, 0xff};
    for (auto sampling : {0x11, 0x12, 0x21, 0x22, 0x41}) {
        uvc[13] = sampling;
        require(accepts(uvc), "supported UVC sampling or alignment padding rejected");
    }
    uvc[13] = 0x21;
    auto malformed = uvc;
    malformed[13] = 0x10;
    require(!accepts(malformed), "zero vertical sampling accepted");
    malformed = uvc;
    malformed[6] = 12;
    require(!accepts(malformed), "12-bit frame accepted by baseline decoder");
    malformed = uvc;
    malformed[7] = 4; malformed[8] = 56; malformed[9] = 7; malformed[10] = 128;
    require(!accepts(malformed), "1920x1080 payload accepted for an 800x600 surface");
    malformed = uvc;
    malformed.insert(malformed.begin() + 35, uvc.begin(), uvc.end());
    require(!accepts(malformed), "nested SOI bypassed the validated UVC header");
    malformed = uvc;
    malformed[33] = 62;
    require(!accepts(malformed), "invalid baseline scan accepted");
    malformed = uvc;
    malformed[37] = 0;
    require(!accepts(malformed), "missing EOI hidden by UVC alignment padding");
    const std::vector<unsigned char> mono{
        0xff, 0xd8, 0xff, 0xc0, 0, 11, 8, 2, 88, 3, 32, 1, 1, 0x11, 0,
        0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 42, 0xff, 0xd9};
    require(accepts(mono), "grayscale SOF0 rejected");
}

void sampling() {
    // 30 FPS 经 timeval 截至微秒。相邻帧差选样会把 15 FPS 降为 10 FPS。
    for (double fps : {0., 7., 7.5, 15., 20., 30., 60.}) {
        FrameSampler detector(fps);
        unsigned count = 0;
        for (uint64_t i = 0; i < 30 * 3600; ++i) {
            const bool selected = detector.select(123456789.0 + double(i * 1000000 / 30) / 1000);
            count += selected;
            if (fps == 15) require(selected == (i % 2 == 0), "microsecond rounding shifted detector cadence");
        }
        const double expected = (!fps || fps > 30) ? 30 : fps;
        require(count == expected * 3600, "detector cadence drifted off the source clock");
    }
    FrameSampler close_rates(30);
    unsigned selected_frames = 0;
    for (uint64_t frame = 0; frame < 1210; ++frame)
        selected_frames += close_rates.select(frame * (1000.0 / 30.10699178900224));
    require(selected_frames == 1205, "near-source detector rate dropped to half");
    FrameSampler equal_rates(30);
    WebFrameRate equal_web(30);
    for (unsigned i = 0; i < 600; ++i) {
        const double time = 1000000.0 + i * 1000.0 / 30 - (i % 2) * 0.1;
        require(equal_rates.select(time) && equal_web.select(time),
                "alternating source jitter halved the detector or web rate");
        require(!equal_rates.select(time + 0.2) && !equal_web.select(time + 0.2),
                "jitter compensation admitted a second frame in the same slot");
    }
    FrameSampler media(30, FrameSampler::Timing::FixedRate);
    require(media.select(0) && !media.select(33.23) && media.select(33.333),
            "fixed-rate media adopted the live clock tolerance");
    FrameSampler high_rate(1000);
    require(high_rate.select(0) && !high_rate.select(0.95) && high_rate.select(0.99),
            "source tolerance exceeded two percent of a short period");
    FrameSampler gap(10);
    require(gap.select(1000) && !gap.select(1050) && gap.select(601050) &&
            !gap.select(601070) && gap.select(601100), "missed slots caused detector burst or drift");
    rejects([] { FrameSampler bad(-1); });
    rejects([] { FrameSampler bad(std::numeric_limits<double>::infinity()); });
    rejects([&] { gap.select(std::numeric_limits<double>::quiet_NaN()); });
    rejects([] { WebFrameRate bad(31); });
    WebFrameRate off(0);
    require(!off.select(0), "disabled publisher selected a frame");
    for (unsigned fps : {1U, 7U, 10U, 15U, 30U}) {
        WebFrameRate rate(fps);
        unsigned sent = 0;
        for (unsigned i = 0; i < 300; ++i)
            sent += rate.select(125123456.25 + i * 1000.0 / 30);
        require(sent == fps * 10 && rate.skipped() == 300 - sent, "sampling drifted off the source clock");
    }
    WebFrameRate rate(10);
    require(rate.select(500) && !rate.select(530) && rate.select(1510) && !rate.select(1520),
            "publisher tried to replay missed intervals after a source gap");
}

void publication() {
    Fixture fixture;
    const auto path = fs::path(fixture.path) / "frames";
    WebFrameRing ring(path);
    rejects([&] { WebFrameRing existing(path); });
    WebFrameRing::Images images{image(800, 600, 180), image(800, 600, 30)};
    std::array<EncodedFrame, 2> pair{};
    pair[0].stamp.pair_id = 1;
    rejects([&] { WebFrameRing::describe(pair); });
    pair[1].stamp.pair_id = 1;
    pair[0].stamp.frame_id = 17;
    pair[1].stamp.frame_id = 19;
    auto record = WebFrameRing::describe(pair);
    auto latest = [&] { return Json::parse(std::ifstream(path / "latest.json")); };
    ring.publish(record, images);
    require(latest() == record && latest().at("frame_ids") == Json::array({17, 19}), "lost synchronized IDs");
    rejects([&] { ring.publish(record, images); });
    record["pair_id"] = 2;
    fs::create_directory(path / "2-1.jpg");
    rejects([&] { ring.publish(record, images); });
    require(latest().at("pair_id") == 1 && !fs::exists(path / "2-0.jpg") &&
            !fs::exists(path / "2-1.jpg.tmp"), "partial pair escaped after failure writing the second camera");
    fs::remove(path / "2-1.jpg");
    for (size_t id = 2; id <= WebFrameRing::max_pairs + 4; ++id) {
        record["pair_id"] = id;
        ring.publish(record, images);
    }
    require(ring.retained() == WebFrameRing::max_pairs &&
            ring.retainedBytes() == ring.retained() * (images[0].size() + images[1].size()) &&
            latest().at("pair_id") == WebFrameRing::max_pairs + 4, "web ring count or byte bound failed");
    require(!fs::exists(path / "4-0.jpg") && !fs::exists(path / "4-1.jpg") &&
            fs::exists(path / "5-0.jpg") && fs::exists(path / "5-1.jpg"), "numeric pair eviction failed");
    for (int camera = 0; camera < 2; ++camera) {
        std::ifstream file(path / ("5-" + std::to_string(camera) + ".jpg"), std::ios::binary);
        const std::vector<unsigned char> data(std::istreambuf_iterator<char>(file), {});
        require(data == images[camera], "raw JPEG was re-encoded, swapped or truncated");
    }
    const auto single_path = fs::path(fixture.path) / "single";
    WebFrameRing single(single_path, 1);
    images[1].clear();
    Stamp stamp;
    stamp.frame_id = 7;
    stamp.sequence = 37;
    stamp.timestamp_ms = 123.5;
    record = WebFrameRing::describe(stamp);
    single.publish(record, images);
    const auto published = Json::parse(std::ifstream(single_path / "latest.json"));
    require(published.at("pair_id") == 7 && published.at("frame_ids") == Json::array({7}) &&
            published.at("source_sequences") == Json::array({37}) &&
            published.at("timestamp_ms") == Json::array({123.5}), "single source sequence lost or confused with ID");
    require(fs::exists(single_path / "7-0.jpg") && !fs::exists(single_path / "7-1.jpg"),
            "single-camera publisher requires a second source");
}
}  // namespace

int main() {
    try {
        layout();
        sampling();
        publication();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
