#include "Viewer.h"
#include <cmath>

Viewer::Viewer()
    : m_Window(sf::VideoMode(1280, 720), "Boss Arena - SB3",
               sf::Style::Titlebar | sf::Style::Close) {
    m_Window.setVerticalSyncEnabled(true);
    m_Window.setMouseCursorVisible(false);
    m_Window.setKeyRepeatEnabled(false);
    m_Window.setView(sf::View(sf::FloatRect(0.f, 0.f, SCREEN_W, SCREEN_H)));
}

bool Viewer::isOpen() const {
    return m_Window.isOpen();
}

bool Viewer::isPaused() const {
    return m_Paused;
}

void Viewer::pollEvents() {
    if (!isOpen()) return;

    sf::Event event;
    while (m_Window.pollEvent(event)) {
        if (event.type == sf::Event::Closed ||
            (event.type == sf::Event::KeyPressed &&
             event.key.code == sf::Keyboard::Escape)) {
            close();
            return;
        }
        if (event.type == sf::Event::KeyPressed &&
            event.key.code == sf::Keyboard::Space) {
            m_Paused = !m_Paused;
        }
    }
}

void Viewer::draw(const World& world) {
    if (!isOpen()) return;

    // Прицел показывает направление, выбранное агентом.
    const Player& player = world.player();
    const float angle = player.aim * 2.f * 3.14159265f / 16.f;
    const sf::Vector2f aimPoint(
        player.pos.x + 150.f * std::cos(angle),
        player.pos.y + 150.f * std::sin(angle)
    );

    m_Window.clear();
    m_Renderer.draw(m_Window, world, aimPoint);
    m_Window.display();
}

void Viewer::setTitle(const std::string& title) {
    if (isOpen()) m_Window.setTitle(title);
}

void Viewer::close() {
    m_Window.close();
}
