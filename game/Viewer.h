#pragma once

#include <SFML/Graphics.hpp>
#include <string>
#include "Renderer.h"
#include "World.h"

class Viewer {
public:
    Viewer();
    bool isOpen() const;
    bool isPaused() const;
    void pollEvents();
    void draw(const World& world);
    void setTitle(const std::string& title);
    void close();

private:
    sf::RenderWindow m_Window;
    Renderer m_Renderer;
    bool m_Paused = false;
};
