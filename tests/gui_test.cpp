#define main videostab_gui_main
#include "../src/gui.cpp"
#undef main

#include <cmath>
#include <iostream>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checkProgress(AppState& state, Engine engine, const char* stage,
                   std::size_t current, std::size_t total, double expected) {
    updateProgress(new ProgressUpdate{&state, engine, stage, current, total});
    require(std::abs(gtk_progress_bar_get_fraction(GTK_PROGRESS_BAR(state.progress)) -
                     expected) < 1e-9,
            "incorrect progress fraction");
}

}  // namespace

int main(int argc, char** argv) {
    if (!gtk_init_check(&argc, &argv)) {
        return 77;
    }
    try {
        AppState state;
        GtkWidget* container = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
        g_object_ref_sink(container);
        state.maskButton = gtk_button_new_with_label("Mask");
        state.methodDropDown = gtk_combo_box_text_new();
        state.engineDropDown = gtk_combo_box_text_new();
        state.progress = gtk_progress_bar_new();
        for (GtkWidget* widget : {state.maskButton, state.methodDropDown,
                                  state.engineDropDown, state.progress}) {
            gtk_box_pack_start(GTK_BOX(container), widget, FALSE, FALSE, 0);
        }
        for (const char* engine : {"OpenCV", "FilmCraft", "FFmpeg"}) {
            gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(state.engineDropDown),
                                           engine);
        }
        gtk_widget_set_no_show_all(state.maskButton, TRUE);
        gtk_widget_set_no_show_all(state.methodDropDown, TRUE);
        state.inputPath = "input.mp4";
        gtk_combo_box_set_active(GTK_COMBO_BOX(state.engineDropDown), 0);
        gtk_widget_show_all(container);
        updateEngineControls(&state);
        require(gtk_widget_get_visible(state.maskButton) &&
                    gtk_widget_get_visible(state.methodDropDown),
                "OpenCV controls should be visible");

        gtk_combo_box_set_active(GTK_COMBO_BOX(state.engineDropDown), 1);
        updateEngineControls(&state);
        require(gtk_widget_get_visible(state.maskButton) &&
                    !gtk_widget_get_visible(state.methodDropDown),
                "FilmCraft should show only the mask control");

        gtk_combo_box_set_active(GTK_COMBO_BOX(state.engineDropDown), 2);
        updateEngineControls(&state);
        gtk_widget_show_all(container);
        require(!gtk_widget_get_visible(state.maskButton) &&
                    !gtk_widget_get_visible(state.methodDropDown),
                "FFmpeg controls should remain hidden after show_all");

        gtk_combo_box_set_active(GTK_COMBO_BOX(state.engineDropDown), 0);
        updateEngineControls(&state);
        require(gtk_widget_get_visible(state.maskButton) &&
                    gtk_widget_get_visible(state.methodDropDown),
                "OpenCV controls should reappear");

        state.processing = true;
        updateEngineControls(&state);
        require(!gtk_widget_get_sensitive(state.maskButton) &&
                    !gtk_widget_get_sensitive(state.methodDropDown),
                "engine controls should be disabled while processing");
        checkProgress(state, Engine::Ffmpeg, "Detect", 0, 100, 0.0);
        checkProgress(state, Engine::Ffmpeg, "Detect", 50, 100, 0.25);
        checkProgress(state, Engine::Ffmpeg, "Detect", 100, 100, 0.5);
        checkProgress(state, Engine::Ffmpeg, "Transform", 0, 100, 0.5);
        checkProgress(state, Engine::Ffmpeg, "Transform", 50, 100, 0.75);
        checkProgress(state, Engine::Ffmpeg, "Transform", 100, 100, 1.0);
        checkProgress(state, Engine::Ffmpeg, "Export", 1, 1, 1.0);
        checkProgress(state, Engine::OpenCv, "Analyze", 50, 100, 0.5);
        updateProgress(new ProgressUpdate{&state, Engine::Ffmpeg, "Detect", 0, 0});
        require(std::string(gtk_progress_bar_get_text(GTK_PROGRESS_BAR(state.progress))) ==
                    "Detect (progress unavailable)",
                "unknown frame count should show indeterminate progress");
        g_object_unref(container);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
