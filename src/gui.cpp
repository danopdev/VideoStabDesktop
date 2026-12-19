#include <gtk/gtk.h>
#include <gdk-pixbuf/gdk-pixbuf.h>
#include <gst/gst.h>
#include "common.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using videostab::Engine;
using videostab::Mode;
using videostab::OpenCvMethod;
using videostab::engineName;
using videostab::modeName;

struct AppState {
    GtkApplication* application = nullptr;
    GtkWidget* window = nullptr;
    GtkWidget* inputLabel = nullptr;
    GtkWidget* statusLabel = nullptr;
    GtkWidget* progress = nullptr;
    GtkWidget* frameSlider = nullptr;
    GtkWidget* playButton = nullptr;
    GtkWidget* openButton = nullptr;
    GtkWidget* maskButton = nullptr;
    GtkWidget* muteButton = nullptr;
    GtkWidget* previewBox = nullptr;
    GtkWidget* sourceColumn = nullptr;
    GtkWidget* sourceLabel = nullptr;
    GtkWidget* sourceVideo = nullptr;
    GtkWidget* maskCanvas = nullptr;
    GtkWidget* maskWindow = nullptr;
    GtkWidget* previewModeSelector = nullptr;
    GtkWidget* resultLabel = nullptr;
    GtkWidget* resultColumn = nullptr;
    GtkWidget* resultVideo = nullptr;
    GtkWidget* modeDropDown = nullptr;
    GtkWidget* engineDropDown = nullptr;
    GtkWidget* methodDropDown = nullptr;
    GtkWidget* saveButton = nullptr;
    GtkWidget* runButton = nullptr;
    GtkWidget* cancelButton = nullptr;
    cv::VideoCapture originalCapture;
    GstElement* sourcePlayer = nullptr;
    GstElement* resultPlayer = nullptr;
    guint sourceBusWatch = 0;
    guint resultBusWatch = 0;
    cv::Mat sourceFrame;
    cv::Mat mask;
    std::string inputPath;
    std::string maskPath;
    std::string resultPath;
    std::string temporaryDirectory;
    std::size_t frameCount = 0;
    int frameWidth = 0;
    int frameHeight = 0;
    int frameIndex = 0;
    guint playbackTimer = 0;
    std::thread stabilizationThread;
    std::atomic_bool cancelRequested = false;
    bool processing = false;
    bool hasResult = false;
    bool sourcePlaying = false;
    Mode resultMode = Mode::Padding;
    bool drawingMask = false;
    bool maskErase = false;
    bool syncingFrameSlider = false;
    cv::Point previousBrushPoint;
    double dragStartX = 0.0;
    double dragStartY = 0.0;
};

GdkPixbuf* pixbufFromBgr(const cv::Mat& frame) {
    if (frame.empty()) {
        return nullptr;
    }
    cv::Mat rgb;
    cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);
    GdkPixbuf* pixbuf = gdk_pixbuf_new(
        GDK_COLORSPACE_RGB, FALSE, 8, rgb.cols, rgb.rows);
    if (pixbuf == nullptr) {
        return nullptr;
    }
    const int destinationStride = gdk_pixbuf_get_rowstride(pixbuf);
    const int sourceStride = static_cast<int>(rgb.step);
    auto* destination = gdk_pixbuf_get_pixels(pixbuf);
    for (int row = 0; row < rgb.rows; ++row) {
        std::copy_n(rgb.ptr<unsigned char>(row), sourceStride,
                    destination + row * destinationStride);
    }
    return pixbuf;
}

GdkPixbuf* maskedPreview(const cv::Mat& frame, const cv::Mat& mask) {
    cv::Mat shown = frame.clone();
    cv::Mat green(frame.size(), frame.type(), cv::Scalar(40, 190, 40));
    green.copyTo(shown, mask);
    cv::addWeighted(frame, 0.55, shown, 0.45, 0.0, shown);
    return pixbufFromBgr(shown);
}

void setStatus(AppState* state, const std::string& text) {
    gtk_label_set_text(GTK_LABEL(state->statusLabel), text.c_str());
}

void updateEngineControls(AppState* state) {
    const int engine =
        gtk_combo_box_get_active(GTK_COMBO_BOX(state->engineDropDown));
    const bool ready = !state->processing && !state->inputPath.empty();
    gtk_widget_set_visible(state->maskButton, engine != 2);
    gtk_widget_set_visible(state->methodDropDown, engine == 0);
    gtk_widget_set_sensitive(state->maskButton, ready && engine != 2);
    gtk_widget_set_sensitive(state->methodDropDown, ready && engine == 0);
}

std::filesystem::path suggestedOutputPath(const AppState* state, Mode mode) {
    const std::filesystem::path input =
        std::filesystem::absolute(state->inputPath);
    std::filesystem::path outputBase =
        input.parent_path() /
        (input.stem().string() + "-" +
         videostab::lowercase(modeName(mode)) + input.extension().string());
    std::error_code error;
    for (std::size_t suffix = 0;; ++suffix) {
        std::filesystem::path candidate = outputBase;
        if (suffix > 0) {
            std::ostringstream padded;
            padded << '-' << std::setw(3) << std::setfill('0') << suffix;
            candidate = outputBase.parent_path() /
                        (outputBase.stem().string() + padded.str() +
                         outputBase.extension().string());
        }
        const bool exists = std::filesystem::exists(candidate, error);
        if (error) {
            throw std::runtime_error("could not inspect output path '" +
                                     candidate.string() + "': " +
                                     error.message());
        }
        if (!exists) {
            return candidate;
        }
    }
}

void ensureTemporaryDirectory(AppState* state) {
    if (!state->temporaryDirectory.empty()) {
        return;
    }
    GError* error = nullptr;
    gchar* directory = g_dir_make_tmp("videostab-preview-XXXXXX", &error);
    if (directory == nullptr) {
        const std::string message =
            error != nullptr ? error->message
                             : "could not create temporary output directory";
        g_clear_error(&error);
        throw std::runtime_error(message);
    }
    state->temporaryDirectory = directory;
    g_free(directory);
}

void applyPreviewLayout(AppState* state, int mode) {
    if (!state->hasResult) {
        gtk_orientable_set_orientation(GTK_ORIENTABLE(state->previewBox),
                                       GTK_ORIENTATION_HORIZONTAL);
        gtk_box_set_homogeneous(GTK_BOX(state->previewBox), FALSE);
        gtk_widget_hide(state->resultColumn);
        gtk_widget_hide(state->previewModeSelector);
        gtk_widget_show(state->sourceColumn);
        gtk_widget_hide(state->resultLabel);
        return;
    }

    gtk_widget_show(state->previewModeSelector);
    gtk_widget_show(state->sourceColumn);
    gtk_widget_show(state->resultColumn);
    gtk_widget_show(state->sourceLabel);
    gtk_widget_show(state->resultLabel);
    gtk_box_set_homogeneous(GTK_BOX(state->previewBox), FALSE);
    switch (mode) {
        case 0:
            gtk_widget_show(state->sourceColumn);
            gtk_widget_hide(state->resultColumn);
            break;
        case 1:
            gtk_widget_hide(state->sourceColumn);
            gtk_widget_show(state->resultColumn);
            break;
        case 2:
            gtk_orientable_set_orientation(GTK_ORIENTABLE(state->previewBox),
                                           GTK_ORIENTATION_HORIZONTAL);
            gtk_box_set_homogeneous(GTK_BOX(state->previewBox), TRUE);
            break;
        case 3:
            gtk_orientable_set_orientation(GTK_ORIENTABLE(state->previewBox),
                                           GTK_ORIENTATION_VERTICAL);
            break;
        default:
            gtk_combo_box_set_active(GTK_COMBO_BOX(state->previewModeSelector),
                                     2);
            return;
    }
}

void previewModeChanged(GtkComboBox* combo, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    applyPreviewLayout(state, gtk_combo_box_get_active(combo));
}

GtkWidget* videoWithLabel(GtkWidget* video, GtkWidget** labelOut,
                          const char* labelText) {
    GtkWidget* column = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    GtkWidget* label = gtk_label_new(labelText);
    gtk_widget_set_halign(label, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(column), label, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(column), video, TRUE, TRUE, 0);
    *labelOut = label;
    return column;
}

void seekPlayer(GstElement* player, double fps, int frameIndex) {
    if (player == nullptr || fps <= 0) {
        return;
    }
    gst_element_seek_simple(
        player, GST_FORMAT_TIME,
        static_cast<GstSeekFlags>(GST_SEEK_FLAG_FLUSH |
                                  GST_SEEK_FLAG_ACCURATE),
        static_cast<gint64>(frameIndex / fps * GST_SECOND));
}

void updatePreviews(AppState* state) {
    const double fps = state->originalCapture.get(cv::CAP_PROP_FPS);
    seekPlayer(state->sourcePlayer, fps, state->frameIndex);
    seekPlayer(state->resultPlayer, fps, state->frameIndex);
    state->syncingFrameSlider = true;
    gtk_range_set_value(GTK_RANGE(state->frameSlider), state->frameIndex);
    state->syncingFrameSlider = false;
}

void clearPlayer(GstElement*& player, guint& busWatch, GtkWidget* container) {
    if (busWatch != 0) {
        g_source_remove(busWatch);
        busWatch = 0;
    }
    if (player != nullptr) {
        gst_element_set_state(player, GST_STATE_NULL);
        gst_object_unref(player);
        player = nullptr;
    }
    GList* children = gtk_container_get_children(GTK_CONTAINER(container));
    for (GList* child = children; child != nullptr; child = child->next) {
        gtk_widget_destroy(GTK_WIDGET(child->data));
    }
    g_list_free(children);
}

void stopSourcePlayback(AppState* state);

gboolean playerBusMessage(GstBus*, GstMessage* message, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
        GError* error = nullptr;
        gchar* debug = nullptr;
        gst_message_parse_error(message, &error, &debug);
        setStatus(state, error != nullptr ? error->message
                                          : "Video playback failed.");
        g_clear_error(&error);
        g_free(debug);
        stopSourcePlayback(state);
    } else if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS) {
        gint64 position = 0;
        gint64 duration = 0;
        if (state->sourcePlaying &&
            gst_element_query_position(state->sourcePlayer, GST_FORMAT_TIME,
                                       &position) &&
            gst_element_query_duration(state->sourcePlayer, GST_FORMAT_TIME,
                                       &duration) &&
            position + GST_MSECOND * 100 < duration) {
            return G_SOURCE_CONTINUE;
        }
        stopSourcePlayback(state);
        if (state->frameCount > 0) {
            state->frameIndex = static_cast<int>(state->frameCount) - 1;
            state->syncingFrameSlider = true;
            gtk_range_set_value(GTK_RANGE(state->frameSlider),
                                state->frameIndex);
            state->syncingFrameSlider = false;
        }
    }
    return G_SOURCE_CONTINUE;
}

void openPlayer(AppState* state, const char* path, GstElement*& player,
                guint& busWatch, GtkWidget* videoContainer) {
    clearPlayer(player, busWatch, videoContainer);
    GstElement* newPlayer = gst_element_factory_make("playbin", nullptr);
    GstElement* videoSink = gst_element_factory_make("gtksink", nullptr);
    if (newPlayer == nullptr || videoSink == nullptr) {
        if (newPlayer != nullptr) {
            gst_object_unref(newPlayer);
        }
        if (videoSink != nullptr) {
            gst_object_unref(videoSink);
        }
        throw std::runtime_error(
            "GStreamer playbin or GTK video sink is unavailable.");
    }

    GtkWidget* videoWidget = nullptr;
    g_object_get(videoSink, "widget", &videoWidget, nullptr);
    if (videoWidget == nullptr) {
        gst_object_unref(newPlayer);
        gst_object_unref(videoSink);
        throw std::runtime_error("Could not create the video playback widget.");
    }
    gtk_box_pack_start(GTK_BOX(videoContainer), videoWidget, TRUE, TRUE, 0);
    gtk_widget_show(videoWidget);
    g_object_unref(videoWidget);
    const gboolean muteAudio =
        state->muteButton != nullptr &&
        gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(state->muteButton));
    g_object_set(newPlayer, "video-sink", videoSink, "mute", muteAudio, nullptr);
    gst_object_unref(videoSink);

    GError* error = nullptr;
    gchar* uri = g_filename_to_uri(path, nullptr, &error);
    if (uri == nullptr) {
        gst_object_unref(newPlayer);
        const std::string message =
            error != nullptr ? error->message : "Could not open video path.";
        g_clear_error(&error);
        throw std::runtime_error(message);
    }
    g_object_set(newPlayer, "uri", uri, nullptr);
    g_free(uri);

    player = newPlayer;
    GstBus* bus = gst_element_get_bus(player);
    busWatch = gst_bus_add_watch(bus, playerBusMessage, state);
    gst_object_unref(bus);
    if (gst_element_set_state(player, GST_STATE_PAUSED) ==
        GST_STATE_CHANGE_FAILURE) {
        clearPlayer(player, busWatch, videoContainer);
        throw std::runtime_error("Could not prepare the video preview.");
    }
}

void stopSourcePlayback(AppState* state) {
    if (state->playbackTimer != 0) {
        g_source_remove(state->playbackTimer);
        state->playbackTimer = 0;
    }
    if (state->sourcePlayer != nullptr) {
        gint64 position = 0;
        if (gst_element_query_position(state->sourcePlayer, GST_FORMAT_TIME,
                                       &position)) {
            const double fps = state->originalCapture.get(cv::CAP_PROP_FPS);
            if (fps > 0) {
                state->frameIndex = static_cast<int>(
                    static_cast<double>(position) * fps / GST_SECOND);
            }
        }
    }
    state->sourcePlaying = false;
    if (state->sourcePlayer != nullptr) {
        gst_element_set_state(state->sourcePlayer, GST_STATE_PAUSED);
    }
    if (state->resultPlayer != nullptr) {
        gst_element_set_state(state->resultPlayer, GST_STATE_PAUSED);
    }
    state->syncingFrameSlider = true;
    gtk_range_set_value(GTK_RANGE(state->frameSlider), state->frameIndex);
    state->syncingFrameSlider = false;
    if (state->playButton != nullptr) {
        gtk_button_set_label(GTK_BUTTON(state->playButton), "Play");
    }
}

gboolean drawMaskCanvas(GtkWidget* widget, cairo_t* cr, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (state->sourceFrame.empty()) {
        return FALSE;
    }
    GdkPixbuf* pixbuf = maskedPreview(state->sourceFrame, state->mask);
    if (pixbuf == nullptr) {
        return FALSE;
    }
    const int width = gtk_widget_get_allocated_width(widget);
    const int height = gtk_widget_get_allocated_height(widget);
    const double scale = std::min(
        static_cast<double>(width) / gdk_pixbuf_get_width(pixbuf),
        static_cast<double>(height) / gdk_pixbuf_get_height(pixbuf));
    const double drawnWidth = gdk_pixbuf_get_width(pixbuf) * scale;
    const double drawnHeight = gdk_pixbuf_get_height(pixbuf) * scale;
    const double offsetX = (width - drawnWidth) / 2.0;
    const double offsetY = (height - drawnHeight) / 2.0;
    cairo_save(cr);
    cairo_translate(cr, offsetX, offsetY);
    cairo_scale(cr, scale, scale);
    gdk_cairo_set_source_pixbuf(cr, pixbuf, 0, 0);
    cairo_paint(cr);
    cairo_restore(cr);
    g_object_unref(pixbuf);
    return FALSE;
}

bool canvasPoint(AppState* state, double x, double y, cv::Point& point) {
    const int canvasWidth = gtk_widget_get_allocated_width(state->maskCanvas);
    const int canvasHeight = gtk_widget_get_allocated_height(state->maskCanvas);
    if (canvasWidth <= 0 || canvasHeight <= 0 || state->frameWidth <= 0 ||
        state->frameHeight <= 0) {
        return false;
    }
    const double scale = std::min(
        static_cast<double>(canvasWidth) / state->frameWidth,
        static_cast<double>(canvasHeight) / state->frameHeight);
    const double offsetX = (canvasWidth - state->frameWidth * scale) / 2.0;
    const double offsetY = (canvasHeight - state->frameHeight * scale) / 2.0;
    const double imageX = (x - offsetX) / scale;
    const double imageY = (y - offsetY) / scale;
    if (imageX < 0 || imageY < 0 || imageX >= state->frameWidth ||
        imageY >= state->frameHeight) {
        return false;
    }
    point = cv::Point(static_cast<int>(imageX), static_cast<int>(imageY));
    return true;
}

void paintMaskSegment(AppState* state, double x, double y) {
    cv::Point point;
    if (!canvasPoint(state, x, y, point)) {
        return;
    }
    const cv::Scalar color = state->maskErase ? cv::Scalar(0) : cv::Scalar(255);
    const int brushRadius = std::max(4, state->frameWidth / 100);
    cv::line(state->mask, state->previousBrushPoint, point, color,
             brushRadius * 2 + 1, cv::LINE_AA);
    cv::circle(state->mask, point, brushRadius, color, cv::FILLED, cv::LINE_AA);
    state->previousBrushPoint = point;
    gtk_widget_queue_draw(state->maskCanvas);
}

void brushDragBegin(GtkGestureDrag* gesture, double x, double y,
                    gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    cv::Point point;
    if (!canvasPoint(state, x, y, point)) {
        return;
    }
    state->drawingMask = true;
    state->maskErase =
        gtk_gesture_single_get_current_button(GTK_GESTURE_SINGLE(gesture)) == 3;
    state->previousBrushPoint = point;
    state->dragStartX = x;
    state->dragStartY = y;
    paintMaskSegment(state, x, y);
}

void brushDragUpdate(GtkGestureDrag*, double offsetX, double offsetY,
                     gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (!state->drawingMask) {
        return;
    }
    paintMaskSegment(state, state->dragStartX + offsetX,
                     state->dragStartY + offsetY);
}

void brushDragEnd(GtkGestureDrag*, double, double, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    state->drawingMask = false;
    if (!state->maskPath.empty()) {
        try {
            if (!cv::imwrite(state->maskPath, state->mask)) {
                setStatus(state, "Could not save edited mask.");
            }
        } catch (const cv::Exception& error) {
            setStatus(state, error.what());
        }
    }
    if (state->maskCanvas != nullptr) {
        gtk_widget_queue_draw(state->maskCanvas);
    }
}

void chooseMask(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    GtkFileChooserNative* chooser = gtk_file_chooser_native_new(
        "Open mask image",
        GTK_WINDOW(state->maskWindow != nullptr ? state->maskWindow
                                                : state->window),
        GTK_FILE_CHOOSER_ACTION_OPEN,
        "Open", "Cancel");
    g_signal_connect(
        chooser, "response",
        G_CALLBACK(+[](GtkNativeDialog* dialog, int response, gpointer data) {
            auto* current = static_cast<AppState*>(data);
            if (response == GTK_RESPONSE_ACCEPT) {
                GFile* file = gtk_file_chooser_get_file(
                    GTK_FILE_CHOOSER(dialog));
                char* path = file != nullptr ? g_file_get_path(file) : nullptr;
                if (path == nullptr) {
                    setStatus(current, "Could not access the selected mask.");
                } else {
                    try {
                        cv::Mat loaded = cv::imread(path, cv::IMREAD_GRAYSCALE);
                        if (!loaded.empty() &&
                            loaded.size() == cv::Size(current->frameWidth,
                                                      current->frameHeight)) {
                            cv::threshold(loaded, current->mask, 0, 255,
                                          cv::THRESH_BINARY);
                            current->maskPath = path;
                            setStatus(current, "Mask loaded.");
                            if (current->maskCanvas != nullptr) {
                                gtk_widget_queue_draw(current->maskCanvas);
                            }
                        } else {
                            setStatus(current,
                                      "Mask must be a readable image matching "
                                      "the video dimensions.");
                        }
                    } catch (const std::exception& error) {
                        setStatus(current, error.what());
                    }
                }
                g_free(path);
                if (file != nullptr) {
                    g_object_unref(file);
                }
            }
            g_object_unref(dialog);
        }),
        state);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(chooser));
}

void clearMask(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    state->mask.setTo(cv::Scalar(0));
    if (!state->maskPath.empty()) {
        try {
            if (!cv::imwrite(state->maskPath, state->mask)) {
                setStatus(state, "Could not save cleared mask.");
                return;
            }
        } catch (const cv::Exception& error) {
            setStatus(state, error.what());
            return;
        }
    }
    if (state->maskCanvas != nullptr) {
        gtk_widget_queue_draw(state->maskCanvas);
    }
    setStatus(state, "Mask cleared. Paint white to include image regions.");
}

bool persistMask(AppState* state) {
    if (state->inputPath.empty() || state->mask.empty()) {
        setStatus(state, "Open a video before saving a mask.");
        return false;
    }
    if (state->maskPath.empty()) {
        state->maskPath =
            (std::filesystem::path(state->inputPath).parent_path() /
             (std::filesystem::path(state->inputPath).stem().string() +
              "-mask.png"))
                .string();
    }
    try {
        if (!cv::imwrite(state->maskPath, state->mask)) {
            setStatus(state, "Could not save mask.");
            return false;
        }
    } catch (const cv::Exception& error) {
        setStatus(state, error.what());
        return false;
    } catch (const std::exception& error) {
        setStatus(state, error.what());
        return false;
    }
    setStatus(state, ("Saved mask to " + state->maskPath).c_str());
    return true;
}

void saveMask(GtkButton*, gpointer userData) {
    persistMask(static_cast<AppState*>(userData));
}

void openMaskEditor(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (state->inputPath.empty() || state->sourceFrame.empty()) {
        setStatus(state, "Open a video before editing its mask.");
        return;
    }
    if (state->maskWindow != nullptr) {
        gtk_window_present(GTK_WINDOW(state->maskWindow));
        return;
    }

    stopSourcePlayback(state);
    state->maskWindow = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(state->maskWindow), "Edit stabilization mask");
    gtk_window_set_transient_for(GTK_WINDOW(state->maskWindow),
                                 GTK_WINDOW(state->window));
    gtk_window_set_modal(GTK_WINDOW(state->maskWindow), TRUE);
    gtk_window_set_default_size(GTK_WINDOW(state->maskWindow), 900, 600);
    GtkWidget* root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(root), 12);
    gtk_container_add(GTK_CONTAINER(state->maskWindow), root);
    gtk_box_pack_start(
        GTK_BOX(root),
        gtk_label_new(
            "Edit the stabilization mask on the first frame. White includes "
            "regions; black excludes them. Left-drag includes; right-drag "
            "excludes."),
        FALSE, FALSE, 0);

    state->maskCanvas = gtk_drawing_area_new();
    gtk_widget_set_size_request(state->maskCanvas, 640, 360);
    gtk_widget_set_hexpand(state->maskCanvas, TRUE);
    gtk_widget_set_vexpand(state->maskCanvas, TRUE);
    g_signal_connect(state->maskCanvas, "draw", G_CALLBACK(drawMaskCanvas),
                     state);
    gtk_box_pack_start(GTK_BOX(root), state->maskCanvas, TRUE, TRUE, 0);

    GtkGesture* leftBrush = gtk_gesture_drag_new(state->maskCanvas);
    gtk_gesture_single_set_button(GTK_GESTURE_SINGLE(leftBrush), 1);
    g_signal_connect(leftBrush, "drag-begin", G_CALLBACK(brushDragBegin), state);
    g_signal_connect(leftBrush, "drag-update", G_CALLBACK(brushDragUpdate), state);
    g_signal_connect(leftBrush, "drag-end", G_CALLBACK(brushDragEnd), state);
    GtkGesture* rightBrush = gtk_gesture_drag_new(state->maskCanvas);
    gtk_gesture_single_set_button(GTK_GESTURE_SINGLE(rightBrush), 3);
    g_signal_connect(rightBrush, "drag-begin", G_CALLBACK(brushDragBegin), state);
    g_signal_connect(rightBrush, "drag-update", G_CALLBACK(brushDragUpdate), state);
    g_signal_connect(rightBrush, "drag-end", G_CALLBACK(brushDragEnd), state);

    GtkWidget* buttons = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_box_pack_start(GTK_BOX(root), buttons, FALSE, FALSE, 0);
    GtkWidget* loadButton = gtk_button_new_with_label("Load mask…");
    GtkWidget* clearButton = gtk_button_new_with_label("Clear mask");
    GtkWidget* saveButton = gtk_button_new_with_label("Save mask");
    GtkWidget* closeButton = gtk_button_new_with_label("Done");
    gtk_box_pack_start(GTK_BOX(buttons), loadButton, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(buttons), clearButton, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(buttons), saveButton, FALSE, FALSE, 0);
    gtk_box_pack_end(GTK_BOX(buttons), closeButton, FALSE, FALSE, 0);
    g_signal_connect(loadButton, "clicked", G_CALLBACK(chooseMask), state);
    g_signal_connect(clearButton, "clicked", G_CALLBACK(clearMask), state);
    g_signal_connect(saveButton, "clicked", G_CALLBACK(saveMask), state);
    g_signal_connect_swapped(closeButton, "clicked",
                             G_CALLBACK(gtk_widget_destroy), state->maskWindow);
    g_signal_connect(
        state->maskWindow, "destroy",
        G_CALLBACK(+[](GtkWidget*, gpointer data) {
            auto* current = static_cast<AppState*>(data);
            current->maskWindow = nullptr;
            current->maskCanvas = nullptr;
            current->drawingMask = false;
        }),
        state);
    gtk_widget_show_all(state->maskWindow);
}

void muteChanged(GtkToggleButton* button, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    const gboolean muted = gtk_toggle_button_get_active(button);
    if (state->sourcePlayer != nullptr) {
        g_object_set(state->sourcePlayer, "mute", muted, nullptr);
    }
    if (state->resultPlayer != nullptr) {
        g_object_set(state->resultPlayer, "mute", muted, nullptr);
    }
}

void saveOutput(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    std::error_code resultError;
    const bool resultExists =
        !state->resultPath.empty() &&
        std::filesystem::exists(state->resultPath, resultError);
    if (resultError) {
        setStatus(state, "Could not inspect the stabilized video: " +
                             resultError.message());
        return;
    }
    if (!resultExists) {
        setStatus(state, "Stabilize a video before saving it.");
        return;
    }

    std::filesystem::path suggested;
    try {
        suggested = suggestedOutputPath(state, state->resultMode);
    } catch (const std::exception& error) {
        setStatus(state, error.what());
        return;
    }

    GtkFileChooserNative* chooser = gtk_file_chooser_native_new(
        "Save stabilized video", GTK_WINDOW(state->window),
        GTK_FILE_CHOOSER_ACTION_SAVE, "Save", "Cancel");
    gtk_file_chooser_set_do_overwrite_confirmation(GTK_FILE_CHOOSER(chooser),
                                                   TRUE);
    gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(chooser),
                                      suggested.filename().c_str());
    const std::string folder = suggested.parent_path().string();
    if (!gtk_file_chooser_set_current_folder(GTK_FILE_CHOOSER(chooser),
                                             folder.c_str())) {
        g_object_unref(chooser);
        setStatus(state, "Could not open the input video's folder.");
        return;
    }
    g_signal_connect(
        chooser, "response",
        G_CALLBACK(+[](GtkNativeDialog* dialog, int response, gpointer data) {
            auto* current = static_cast<AppState*>(data);
            if (response == GTK_RESPONSE_ACCEPT) {
                GFile* destination = gtk_file_chooser_get_file(
                    GTK_FILE_CHOOSER(dialog));
                GFile* source = g_file_new_for_path(current->resultPath.c_str());
                GError* error = nullptr;
                if (destination == nullptr) {
                    setStatus(current, "Could not access the save destination.");
                } else if (!g_file_copy(source, destination,
                                        G_FILE_COPY_OVERWRITE, nullptr, nullptr,
                                        nullptr, &error)) {
                    setStatus(current, error != nullptr
                                           ? error->message
                                           : "Could not save stabilized video.");
                    g_clear_error(&error);
                } else {
                    char* destinationPath = g_file_get_path(destination);
                    setStatus(current, destinationPath != nullptr
                                           ? ("Saved stabilized video to " +
                                              std::string(destinationPath))
                                           : "Stabilized video saved.");
                    g_free(destinationPath);
                }
                if (destination != nullptr) {
                    g_object_unref(destination);
                }
                g_object_unref(source);
            }
            g_object_unref(dialog);
        }),
        state);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(chooser));
}

void openVideo(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    GtkFileChooserNative* chooser = gtk_file_chooser_native_new(
        "Open video", GTK_WINDOW(state->window), GTK_FILE_CHOOSER_ACTION_OPEN,
        "Open", "Cancel");
    GtkFileFilter* videoFilter = gtk_file_filter_new();
    gtk_file_filter_set_name(videoFilter, "Video files");
    gtk_file_filter_add_mime_type(videoFilter, "video/*");
    constexpr const char* videoPatterns[] = {
        "*.3g2", "*.3gp", "*.asf", "*.avi", "*.flv", "*.m2ts", "*.m2v",
        "*.m4v", "*.mkv", "*.mov", "*.mp4", "*.mpeg", "*.mpg", "*.mxf",
        "*.mts", "*.ogv", "*.ts", "*.vob", "*.webm", "*.wmv"};
    for (const char* pattern : videoPatterns) {
        gtk_file_filter_add_pattern(videoFilter, pattern);
    }
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(chooser), videoFilter);
    g_object_unref(videoFilter);
    g_signal_connect(
        chooser, "response",
        G_CALLBACK(+[](GtkNativeDialog* dialog, int response, gpointer data) {
            auto* current = static_cast<AppState*>(data);
            if (response == GTK_RESPONSE_ACCEPT) {
                GFile* file = gtk_file_chooser_get_file(
                    GTK_FILE_CHOOSER(dialog));
                char* path = file != nullptr ? g_file_get_path(file) : nullptr;
                stopSourcePlayback(current);
                if (current->maskWindow != nullptr) {
                    gtk_widget_destroy(current->maskWindow);
                }
                clearPlayer(current->sourcePlayer, current->sourceBusWatch,
                            current->sourceVideo);
                clearPlayer(current->resultPlayer, current->resultBusWatch,
                            current->resultVideo);
                current->originalCapture.release();
                current->hasResult = false;
                applyPreviewLayout(current, 2);
                current->resultPath.clear();
                gtk_widget_set_sensitive(current->saveButton, FALSE);
                gtk_label_set_text(GTK_LABEL(current->inputLabel),
                                   "No video selected");
                current->sourceFrame.release();
                current->mask.release();
                current->inputPath.clear();
                current->frameCount = 0;
                current->frameWidth = 0;
                current->frameHeight = 0;
                gtk_widget_hide(current->sourceLabel);
                gtk_widget_set_sensitive(current->frameSlider, FALSE);
                gtk_widget_set_sensitive(current->playButton, FALSE);
                gtk_widget_set_sensitive(current->maskButton, FALSE);
                gtk_widget_set_sensitive(current->modeDropDown, FALSE);
                gtk_widget_set_sensitive(current->engineDropDown, FALSE);
                gtk_widget_set_sensitive(current->methodDropDown, FALSE);
                gtk_widget_set_sensitive(current->runButton, FALSE);
                if (path == nullptr) {
                    setStatus(current, "Could not access the selected file.");
                } else {
                    try {
                        current->originalCapture.open(path);
                        if (!current->originalCapture.isOpened()) {
                            setStatus(current,
                                      "Could not open the selected video.");
                            gtk_label_set_text(
                                GTK_LABEL(current->inputLabel),
                                "No video selected");
                        } else {
                            current->inputPath = path;
                            current->frameCount = static_cast<std::size_t>(
                                current->originalCapture.get(
                                    cv::CAP_PROP_FRAME_COUNT));
                            current->frameWidth = static_cast<int>(
                                current->originalCapture.get(
                                    cv::CAP_PROP_FRAME_WIDTH));
                            current->frameHeight = static_cast<int>(
                                current->originalCapture.get(
                                    cv::CAP_PROP_FRAME_HEIGHT));
                            current->originalCapture.set(
                                cv::CAP_PROP_POS_FRAMES, 0);
                            current->originalCapture.read(
                                current->sourceFrame);
                            openPlayer(current, path, current->sourcePlayer,
                                       current->sourceBusWatch,
                                       current->sourceVideo);
                            current->mask = cv::Mat(
                                current->frameHeight, current->frameWidth,
                                CV_8UC1, cv::Scalar(255));
                            current->maskPath =
                                (std::filesystem::path(current->inputPath)
                                     .parent_path() /
                                 (std::filesystem::path(current->inputPath)
                                      .stem()
                                      .string() +
                                  "-mask.png"))
                                    .string();
                            if (std::filesystem::exists(current->maskPath)) {
                                cv::Mat loaded = cv::imread(
                                    current->maskPath, cv::IMREAD_GRAYSCALE);
                                if (!loaded.empty() &&
                                    loaded.size() == current->mask.size()) {
                                    cv::threshold(
                                        loaded, current->mask, 0, 255,
                                        cv::THRESH_BINARY);
                                }
                            }
                            current->frameIndex = 0;
                            gtk_widget_show(current->sourceLabel);
                            gtk_label_set_text(
                                GTK_LABEL(current->inputLabel),
                                current->inputPath.c_str());
                            gtk_range_set_range(
                                GTK_RANGE(current->frameSlider), 0,
                                current->frameCount > 0
                                    ? current->frameCount - 1
                                    : 0);
                            gtk_widget_set_sensitive(current->frameSlider,
                                                     TRUE);
                            gtk_widget_set_sensitive(current->playButton, TRUE);
                            applyPreviewLayout(current, 2);
                            gtk_widget_set_sensitive(current->modeDropDown,
                                                     TRUE);
                            gtk_widget_set_sensitive(current->engineDropDown,
                                                     TRUE);
                            updateEngineControls(current);
                            gtk_widget_set_sensitive(current->runButton, TRUE);
                            updatePreviews(current);
                            setStatus(current,
                                      gtk_combo_box_get_active(GTK_COMBO_BOX(
                                          current->engineDropDown)) == 2
                                          ? "Ready to stabilize."
                                          : "Use Mask to define regions for "
                                            "stabilization.");
                        }
                    } catch (const std::exception& error) {
                        clearPlayer(current->sourcePlayer,
                                    current->sourceBusWatch,
                                    current->sourceVideo);
                        current->originalCapture.release();
                        current->inputPath.clear();
                        gtk_widget_set_sensitive(current->maskButton, FALSE);
                        gtk_widget_set_sensitive(current->modeDropDown, FALSE);
                        gtk_widget_set_sensitive(current->engineDropDown,
                                                 FALSE);
                        gtk_widget_set_sensitive(current->methodDropDown, FALSE);
                        gtk_widget_set_sensitive(current->runButton, FALSE);
                        gtk_widget_hide(current->sourceLabel);
                        gtk_label_set_text(GTK_LABEL(current->inputLabel),
                                           "No video selected");
                        setStatus(current, error.what());
                    }
                }
                g_free(path);
                if (file != nullptr) {
                    g_object_unref(file);
                }
            }
            g_object_unref(dialog);
        }),
        state);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(chooser));
}

struct ProgressUpdate {
    AppState* state;
    Engine engine;
    std::string stage;
    std::size_t current;
    std::size_t total;
};

gboolean updateProgress(gpointer userData) {
    std::unique_ptr<ProgressUpdate> update(
        static_cast<ProgressUpdate*>(userData));
    if (!update->state->processing) {
        return G_SOURCE_REMOVE;
    }
    if (update->total == 0) {
        gtk_progress_bar_pulse(GTK_PROGRESS_BAR(update->state->progress));
        gtk_progress_bar_set_text(GTK_PROGRESS_BAR(update->state->progress),
                                  (update->stage + " (progress unavailable)").c_str());
        return G_SOURCE_REMOVE;
    }
    double fraction = std::min(
        1.0, static_cast<double>(update->current) /
                 static_cast<double>(update->total));
    if (update->engine == Engine::Ffmpeg) {
        if (update->stage == "Detect") {
            fraction *= 0.5;
        } else if (update->stage == "Transform") {
            fraction = 0.5 + fraction * 0.5;
        }
    }
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(update->state->progress),
                                  fraction);
    gtk_progress_bar_set_text(
        GTK_PROGRESS_BAR(update->state->progress),
        (update->stage + " " +
         std::to_string(static_cast<int>(fraction * 100.0)) + "%")
            .c_str());
    return G_SOURCE_REMOVE;
}

void setProcessingControls(AppState* state, gboolean enabled) {
    gtk_widget_set_sensitive(state->openButton, enabled);
    gtk_widget_set_sensitive(state->runButton, enabled);
    gtk_widget_set_sensitive(state->saveButton,
                             enabled && state->hasResult);
    gtk_widget_set_sensitive(state->frameSlider, enabled);
    gtk_widget_set_sensitive(state->playButton, enabled);
    gtk_widget_set_sensitive(state->modeDropDown, enabled);
    gtk_widget_set_sensitive(state->engineDropDown, enabled);
    updateEngineControls(state);
    gtk_widget_set_visible(state->cancelButton, !enabled);
    gtk_widget_set_sensitive(state->cancelButton, !enabled);
}

struct StabilizationResult {
    AppState* state;
    Mode mode = Mode::Padding;
    std::string output;
    std::string error;
    bool cancelled = false;
};

gboolean finishStabilization(gpointer userData) {
    std::unique_ptr<StabilizationResult> result(
        static_cast<StabilizationResult*>(userData));
    AppState* state = result->state;
    if (state->stabilizationThread.joinable()) {
        state->stabilizationThread.join();
    }
    state->processing = false;
    setProcessingControls(state, TRUE);
    state->cancelRequested.store(false);
    if (result->cancelled) {
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->progress), 0.0);
        gtk_progress_bar_set_text(GTK_PROGRESS_BAR(state->progress),
                                  "Cancelled");
        gtk_widget_set_sensitive(state->saveButton, FALSE);
        setStatus(state, "Stabilization cancelled.");
    } else if (result->error.empty()) {
        state->resultPath = result->output;
        try {
            openPlayer(state, state->resultPath.c_str(), state->resultPlayer,
                       state->resultBusWatch, state->resultVideo);
            if (state->resultPlayer == nullptr) {
                state->hasResult = false;
                applyPreviewLayout(state, 2);
                setStatus(state, "Stabilization completed, but preview could "
                                 "not open the output video.");
            } else {
                state->hasResult = true;
                state->resultMode = result->mode;
                gtk_combo_box_set_active(GTK_COMBO_BOX(
                                             state->previewModeSelector),
                                         2);
                applyPreviewLayout(state, 2);
                state->frameIndex =
                    state->frameCount > 0
                        ? static_cast<int>(state->frameCount / 2)
                        : 0;
                updatePreviews(state);
                gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->progress),
                                              1.0);
                gtk_progress_bar_set_text(GTK_PROGRESS_BAR(state->progress),
                                          "Complete");
                gtk_widget_set_sensitive(state->saveButton, TRUE);
                setStatus(state,
                          "Stabilization complete. Use Save to export the video.");
            }
        } catch (const std::exception& error) {
            clearPlayer(state->resultPlayer, state->resultBusWatch,
                        state->resultVideo);
            state->hasResult = false;
            applyPreviewLayout(state, 2);
            gtk_widget_set_sensitive(state->saveButton, FALSE);
            setStatus(state, error.what());
        }
    } else {
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->progress), 0.0);
        gtk_progress_bar_set_text(GTK_PROGRESS_BAR(state->progress), "");
        gtk_widget_set_sensitive(state->saveButton, FALSE);
        setStatus(state, result->error);
    }
    return G_SOURCE_REMOVE;
}

void stabilize(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (state->inputPath.empty() || state->processing) {
        return;
    }
    stopSourcePlayback(state);
    constexpr Mode modeOptions[] = {Mode::Padding, Mode::Still, Mode::PaddingX,
                                    Mode::PaddingY};
    constexpr Engine engineOptions[] = {Engine::OpenCv, Engine::FilmCraft,
                                        Engine::Ffmpeg};
    constexpr OpenCvMethod methodOptions[] = {
        OpenCvMethod::Similarity, OpenCvMethod::Homography,
        OpenCvMethod::PhaseSimilarity, OpenCvMethod::Phase};
    const int modeIndex =
        gtk_combo_box_get_active(GTK_COMBO_BOX(state->modeDropDown));
    const int engineIndex =
        gtk_combo_box_get_active(GTK_COMBO_BOX(state->engineDropDown));
    const int methodIndex =
        gtk_combo_box_get_active(GTK_COMBO_BOX(state->methodDropDown));
    if (modeIndex < 0 ||
        modeIndex >= static_cast<int>(std::size(modeOptions)) ||
        engineIndex < 0 ||
        engineIndex >= static_cast<int>(std::size(engineOptions)) ||
        methodIndex < 0 ||
        methodIndex >= static_cast<int>(std::size(methodOptions))) {
        setStatus(state, "Select a valid mode, motion engine and OpenCV method.");
        return;
    }
    const Engine engine = engineOptions[engineIndex];
    if (engine != Engine::Ffmpeg && !persistMask(state)) {
        return;
    }
    if (state->maskWindow != nullptr) {
        gtk_widget_destroy(state->maskWindow);
    }
    std::filesystem::path temporaryOutput;
    try {
        ensureTemporaryDirectory(state);
        const std::filesystem::path input(state->inputPath);
        temporaryOutput =
            std::filesystem::path(state->temporaryDirectory) /
            (input.stem().string() + "-" +
             videostab::lowercase(modeName(modeOptions[modeIndex])) +
             input.extension().string());
        std::error_code error;
        std::filesystem::remove(temporaryOutput, error);
        if (error) {
            throw std::runtime_error("could not clear previous preview output: " +
                                     error.message());
        }
    } catch (const std::exception& error) {
        setStatus(state, error.what());
        return;
    }
    clearPlayer(state->resultPlayer, state->resultBusWatch, state->resultVideo);
    state->hasResult = false;
    state->resultPath.clear();
    applyPreviewLayout(state, 2);
    gtk_widget_set_sensitive(state->saveButton, FALSE);
    state->processing = true;
    setProcessingControls(state, FALSE);
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->progress), 0.0);
    gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(state->progress), TRUE);
    gtk_progress_bar_set_text(GTK_PROGRESS_BAR(state->progress), "Starting");
    gtk_button_set_label(GTK_BUTTON(state->cancelButton), "Cancel");
    setStatus(state, "Stabilizing video…");
    state->cancelRequested.store(false);
    const std::string maskPath =
        engine == Engine::Ffmpeg || cv::countNonZero(state->mask) == 0
            ? std::string()
            : state->maskPath;
    const videostab::StabilizeParams params{
        state->inputPath, temporaryOutput.string(), maskPath,
        modeOptions[modeIndex],
        engine, methodOptions[methodIndex]};
    try {
        state->stabilizationThread = std::thread([state, params]() {
            auto result = std::make_unique<StabilizationResult>();
            result->state = state;
            result->mode = params.mode;
            auto lastUpdate = std::chrono::steady_clock::now();
            try {
                result->output = videostab::stabilize(
                    params, [state, engine = params.engine, &lastUpdate](const char* stage,
                                                 std::size_t current,
                                                 std::size_t total) {
                        const auto now = std::chrono::steady_clock::now();
                        if (current < total &&
                            now - lastUpdate < std::chrono::milliseconds(100)) {
                            return;
                        }
                        lastUpdate = now;
                        auto* update =
                            new ProgressUpdate{state, engine, stage, current, total};
                        g_idle_add(updateProgress, update);
                    },
                    &state->cancelRequested);
            } catch (const videostab::StabilizationCancelled&) {
                result->cancelled = true;
            } catch (const std::exception& error) {
                result->error = error.what();
            } catch (...) {
                result->error = "Stabilization failed with an unknown error.";
            }
            g_idle_add(finishStabilization, result.release());
        });
    } catch (const std::exception& error) {
        state->processing = false;
        state->cancelRequested.store(false);
        setProcessingControls(state, TRUE);
        gtk_progress_bar_set_text(GTK_PROGRESS_BAR(state->progress), "");
        setStatus(state, error.what());
    }
}

void cancelStabilization(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (!state->processing) {
        return;
    }
    state->cancelRequested.store(true);
    gtk_widget_set_sensitive(state->cancelButton, FALSE);
    gtk_button_set_label(GTK_BUTTON(state->cancelButton), "Cancelling…");
    setStatus(state, "Cancelling stabilization…");
}

gboolean playbackTick(gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    gint64 position = 0;
    if (gst_element_query_position(state->sourcePlayer, GST_FORMAT_TIME,
                                   &position)) {
        const double fps = state->originalCapture.get(cv::CAP_PROP_FPS);
        if (fps > 0) {
            state->frameIndex = static_cast<int>(
                static_cast<double>(position) * fps / GST_SECOND);
            if (state->frameCount > 0) {
                state->frameIndex = std::min(
                    state->frameIndex, static_cast<int>(state->frameCount) - 1);
            }
        }
    }
    state->syncingFrameSlider = true;
    gtk_range_set_value(GTK_RANGE(state->frameSlider), state->frameIndex);
    state->syncingFrameSlider = false;
    return G_SOURCE_CONTINUE;
}

void togglePlayback(GtkButton*, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (state->playbackTimer != 0) {
        stopSourcePlayback(state);
        updatePreviews(state);
        return;
    }
    if (state->sourcePlayer == nullptr) {
        setStatus(state, "Open a video before starting playback.");
        return;
    }
    if (state->frameCount > 0 &&
        state->frameIndex + 1 >= static_cast<int>(state->frameCount)) {
        state->frameIndex = -1;
        seekPlayer(state->sourcePlayer,
                   state->originalCapture.get(cv::CAP_PROP_FPS), 0);
        seekPlayer(state->resultPlayer,
                   state->originalCapture.get(cv::CAP_PROP_FPS), 0);
    } else {
        seekPlayer(state->sourcePlayer,
                   state->originalCapture.get(cv::CAP_PROP_FPS),
                   state->frameIndex + 1);
        seekPlayer(state->resultPlayer,
                   state->originalCapture.get(cv::CAP_PROP_FPS),
                   state->frameIndex + 1);
    }
    state->sourcePlaying = true;
    if (gst_element_set_state(state->sourcePlayer, GST_STATE_PLAYING) ==
        GST_STATE_CHANGE_FAILURE ||
        (state->resultPlayer != nullptr &&
         gst_element_set_state(state->resultPlayer, GST_STATE_PLAYING) ==
             GST_STATE_CHANGE_FAILURE)) {
        setStatus(state, "Could not start video playback.");
        stopSourcePlayback(state);
        return;
    }
    state->playbackTimer = g_timeout_add(50, playbackTick, state);
    gtk_button_set_label(GTK_BUTTON(state->playButton), "Pause");
}

void frameChanged(GtkRange* range, gpointer userData) {
    auto* state = static_cast<AppState*>(userData);
    if (state->syncingFrameSlider) {
        return;
    }
    if (state->playbackTimer != 0) {
        stopSourcePlayback(state);
    }
    state->frameIndex = static_cast<int>(gtk_range_get_value(range));
    updatePreviews(state);
}

void activate(GtkApplication* application, gpointer) {
    auto* state = new AppState;
    state->application = application;
    state->window = gtk_application_window_new(application);
    gtk_window_set_title(GTK_WINDOW(state->window), "Video Stabilizer");
    gtk_window_set_default_size(GTK_WINDOW(state->window), 1200, 850);
    g_signal_connect(
        state->window, "delete-event",
        G_CALLBACK(+[](GtkWidget*, GdkEvent*, gpointer userData) -> gboolean {
            auto* current = static_cast<AppState*>(userData);
            if (current->processing) {
                return TRUE;
            }
            stopSourcePlayback(current);
            if (current->maskWindow != nullptr) {
                gtk_widget_destroy(current->maskWindow);
            }
            clearPlayer(current->sourcePlayer, current->sourceBusWatch,
                        current->sourceVideo);
            clearPlayer(current->resultPlayer, current->resultBusWatch,
                        current->resultVideo);
            return FALSE;
        }),
        state);

    GtkWidget* root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_set_margin_top(root, 12);
    gtk_widget_set_margin_bottom(root, 12);
    gtk_widget_set_margin_start(root, 12);
    gtk_widget_set_margin_end(root, 12);
    gtk_container_add(GTK_CONTAINER(state->window), root);

    GtkWidget* header = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_box_pack_start(GTK_BOX(root), header, FALSE, FALSE, 0);
    state->inputLabel = gtk_label_new("No video selected");
    gtk_label_set_ellipsize(GTK_LABEL(state->inputLabel), PANGO_ELLIPSIZE_MIDDLE);
    gtk_widget_set_hexpand(state->inputLabel, TRUE);
    gtk_box_pack_start(GTK_BOX(header), state->inputLabel, TRUE, TRUE, 0);

    state->previewBox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_widget_set_vexpand(state->previewBox, TRUE);
    gtk_box_pack_start(GTK_BOX(root), state->previewBox, TRUE, TRUE, 0);

    state->sourceColumn = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_hexpand(state->sourceColumn, TRUE);
    gtk_widget_set_vexpand(state->sourceColumn, TRUE);
    gtk_box_pack_start(GTK_BOX(state->previewBox), state->sourceColumn, TRUE,
                       TRUE, 0);
    state->sourceVideo = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_widget_set_hexpand(state->sourceVideo, TRUE);
    gtk_widget_set_vexpand(state->sourceVideo, TRUE);
    GtkWidget* sourcePanel =
        videoWithLabel(state->sourceVideo, &state->sourceLabel, "Original");
    gtk_box_pack_start(GTK_BOX(state->sourceColumn), sourcePanel, TRUE, TRUE,
                       0);
    state->resultColumn = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_hexpand(state->resultColumn, TRUE);
    gtk_widget_set_vexpand(state->resultColumn, TRUE);
    gtk_box_pack_start(GTK_BOX(state->previewBox), state->resultColumn, TRUE,
                       TRUE, 0);
    state->resultVideo = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_widget_set_hexpand(state->resultVideo, TRUE);
    gtk_widget_set_vexpand(state->resultVideo, TRUE);
    GtkWidget* resultPanel =
        videoWithLabel(state->resultVideo, &state->resultLabel, "Stabilized");
    gtk_box_pack_start(GTK_BOX(state->resultColumn), resultPanel, TRUE, TRUE,
                       0);

    GtkWidget* controls = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_box_pack_start(GTK_BOX(root), controls, FALSE, FALSE, 0);
    const char* previewModes[] = {"Original only", "Stabilized only",
                                  "Both: side by side", "Both: stacked",
                                  nullptr};
    state->previewModeSelector = gtk_combo_box_text_new();
    for (const char** mode = previewModes; *mode != nullptr; ++mode) {
        gtk_combo_box_text_append_text(
            GTK_COMBO_BOX_TEXT(state->previewModeSelector), *mode);
    }
    gtk_combo_box_set_active(GTK_COMBO_BOX(state->previewModeSelector), 2);
    gtk_box_pack_start(GTK_BOX(controls), state->previewModeSelector, FALSE,
                       FALSE, 0);
    g_signal_connect(state->previewModeSelector, "changed",
                     G_CALLBACK(previewModeChanged), state);
    state->playButton = gtk_button_new_with_label("Play");
    gtk_widget_set_sensitive(state->playButton, FALSE);
    gtk_box_pack_start(GTK_BOX(controls), state->playButton, FALSE, FALSE, 0);
    state->frameSlider = gtk_scale_new_with_range(
        GTK_ORIENTATION_HORIZONTAL, 0, 1, 1);
    gtk_widget_set_hexpand(state->frameSlider, TRUE);
    gtk_widget_set_sensitive(state->frameSlider, FALSE);
    gtk_box_pack_start(GTK_BOX(controls), state->frameSlider, TRUE, TRUE, 0);
    g_signal_connect(state->playButton, "clicked", G_CALLBACK(togglePlayback),
                     state);
    g_signal_connect(state->frameSlider, "value-changed",
                     G_CALLBACK(frameChanged), state);

    GtkWidget* actions = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_box_pack_start(GTK_BOX(root), actions, FALSE, FALSE, 0);
    state->openButton = gtk_button_new_with_label("Open");
    gtk_box_pack_start(GTK_BOX(actions), state->openButton, FALSE, FALSE, 0);
    g_signal_connect(state->openButton, "clicked", G_CALLBACK(openVideo), state);
    const char* modeNames[] = {modeName(Mode::Padding), modeName(Mode::Still),
                               modeName(Mode::PaddingX),
                               modeName(Mode::PaddingY), nullptr};
    GtkWidget* modeSelector = gtk_combo_box_text_new();
    for (const char** mode = modeNames; *mode != nullptr; ++mode) {
        gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(modeSelector), *mode);
    }
    gtk_combo_box_set_active(GTK_COMBO_BOX(modeSelector), 0);
    state->modeDropDown = modeSelector;
    gtk_widget_set_sensitive(state->modeDropDown, FALSE);
    gtk_box_pack_start(GTK_BOX(actions), state->modeDropDown, FALSE, FALSE, 0);
    const char* engineNames[] = {engineName(Engine::OpenCv),
                                 engineName(Engine::FilmCraft),
                                 engineName(Engine::Ffmpeg), nullptr};
    GtkWidget* engineSelector = gtk_combo_box_text_new();
    for (const char** engine = engineNames; *engine != nullptr; ++engine) {
        gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(engineSelector),
                                       *engine);
    }
    gtk_combo_box_set_active(GTK_COMBO_BOX(engineSelector), 0);
    state->engineDropDown = engineSelector;
    gtk_widget_set_sensitive(state->engineDropDown, FALSE);
    gtk_box_pack_start(GTK_BOX(actions), state->engineDropDown, FALSE, FALSE,
                       0);
    GtkWidget* methodSelector = gtk_combo_box_text_new();
    for (const OpenCvMethod method : {OpenCvMethod::Similarity,
                                     OpenCvMethod::Homography,
                                     OpenCvMethod::PhaseSimilarity,
                                     OpenCvMethod::Phase}) {
        gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(methodSelector),
                                      videostab::methodName(method));
    }
    gtk_combo_box_set_active(GTK_COMBO_BOX(methodSelector), 3);
    state->methodDropDown = methodSelector;
    gtk_widget_set_no_show_all(methodSelector, TRUE);
    gtk_widget_set_sensitive(methodSelector, FALSE);
    gtk_widget_set_tooltip_text(methodSelector, "OpenCV motion estimation method");
    gtk_box_pack_start(GTK_BOX(actions), methodSelector, FALSE, FALSE, 0);
    g_signal_connect(
        engineSelector, "changed",
        G_CALLBACK(+[](GtkComboBox*, gpointer userData) {
            auto* current = static_cast<AppState*>(userData);
            updateEngineControls(current);
        }), state);
    state->maskButton = gtk_button_new_with_label("Mask");
    gtk_widget_set_no_show_all(state->maskButton, TRUE);
    gtk_widget_set_sensitive(state->maskButton, FALSE);
    gtk_box_pack_start(GTK_BOX(actions), state->maskButton, FALSE, FALSE, 0);
    g_signal_connect(state->maskButton, "clicked",
                     G_CALLBACK(openMaskEditor), state);
    state->runButton = gtk_button_new_with_label("Stabilize");
    gtk_widget_set_sensitive(state->runButton, FALSE);
    gtk_box_pack_start(GTK_BOX(actions), state->runButton, FALSE, FALSE, 0);
    g_signal_connect(state->runButton, "clicked", G_CALLBACK(stabilize), state);
    state->cancelButton = gtk_button_new_with_label("Cancel");
    gtk_widget_set_no_show_all(state->cancelButton, TRUE);
    gtk_widget_hide(state->cancelButton);
    gtk_box_pack_start(GTK_BOX(actions), state->cancelButton, FALSE, FALSE, 0);
    g_signal_connect(state->cancelButton, "clicked",
                     G_CALLBACK(cancelStabilization), state);
    state->muteButton = gtk_check_button_new_with_label("Mute");
    gtk_box_pack_start(GTK_BOX(actions), state->muteButton, FALSE, FALSE, 0);
    g_signal_connect(state->muteButton, "toggled", G_CALLBACK(muteChanged),
                     state);
    state->saveButton = gtk_button_new_with_label("Save");
    gtk_widget_set_sensitive(state->saveButton, FALSE);
    gtk_box_pack_end(GTK_BOX(actions), state->saveButton, FALSE, FALSE, 0);
    g_signal_connect(state->saveButton, "clicked", G_CALLBACK(saveOutput), state);

    state->progress = gtk_progress_bar_new();
    gtk_box_pack_start(GTK_BOX(root), state->progress, FALSE, FALSE, 0);
    GtkWidget* status = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    gtk_box_pack_start(GTK_BOX(root), status, FALSE, FALSE, 0);
    state->statusLabel = gtk_label_new("Open a video to begin.");
    gtk_label_set_xalign(GTK_LABEL(state->statusLabel), 0.0f);
    gtk_widget_set_hexpand(state->statusLabel, TRUE);
    gtk_box_pack_start(GTK_BOX(status), state->statusLabel, TRUE, TRUE, 0);

    g_object_set_data_full(
        G_OBJECT(state->window), "app-state", state,
        +[](gpointer pointer) {
            auto* current = static_cast<AppState*>(pointer);
            if (current->playbackTimer != 0) {
                g_source_remove(current->playbackTimer);
            }
            if (current->sourceBusWatch != 0) {
                g_source_remove(current->sourceBusWatch);
            }
            if (current->resultBusWatch != 0) {
                g_source_remove(current->resultBusWatch);
            }
            if (current->sourcePlayer != nullptr) {
                gst_element_set_state(current->sourcePlayer, GST_STATE_NULL);
                gst_object_unref(current->sourcePlayer);
            }
            if (current->resultPlayer != nullptr) {
                gst_element_set_state(current->resultPlayer, GST_STATE_NULL);
                gst_object_unref(current->resultPlayer);
            }
            if (current->stabilizationThread.joinable()) {
                current->stabilizationThread.join();
            }
            if (!current->temporaryDirectory.empty()) {
                std::error_code error;
                std::filesystem::remove_all(current->temporaryDirectory, error);
                if (error) {
                    g_warning("Could not remove temporary stabilization files: "
                              "%s",
                              error.message().c_str());
                }
            }
            delete current;
        });
    gtk_widget_show_all(state->window);
    updateEngineControls(state);
    applyPreviewLayout(state, 2);
    gtk_widget_hide(state->sourceLabel);
}

}  // namespace

int main(int argc, char** argv) {
    gst_init(&argc, &argv);
    GtkApplication* application =
        gtk_application_new("org.videostab.desktop", G_APPLICATION_DEFAULT_FLAGS);
    g_signal_connect(application, "activate", G_CALLBACK(activate), nullptr);
    const int status =
        g_application_run(G_APPLICATION(application), argc, argv);
    g_object_unref(application);
    return status;
}
