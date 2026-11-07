#include <pybind11/pybind11.h>
#include "Viewer.h"

namespace py = pybind11;

PYBIND11_MODULE(boss_arena_viewer, m) {
    // World уже зарегистрирован в основном модуле; используем тот же тип.
    py::module_::import("boss_arena_core");

    m.doc() = "SFML-просмотр World; создавать Viewer из папки game/";

    py::class_<Viewer>(m, "Viewer")
        .def(py::init<>())
        .def("is_open", &Viewer::isOpen)
        .def("is_paused", &Viewer::isPaused)
        .def("poll_events", &Viewer::pollEvents)
        .def("draw", &Viewer::draw, py::arg("world"))
        .def("set_title", &Viewer::setTitle, py::arg("title"))
        .def("close", &Viewer::close);
}
